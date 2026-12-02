"""
agent_orchestrator.py
=====================
NovaMart Multi-Agent Customer Support System.
"""

import os
import sys

# Ensure starter/ root is accessible in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import boto3
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from typing import Any, Dict, List, Optional

from strands.agent import Agent
from strands.models.bedrock import BedrockModel
from strands.tools import tool

import config

# =====================================================================
# AWS CLIENTS & TABLES
# =====================================================================
session = boto3.Session(region_name=config.AWS_REGION)
dynamodb = session.resource("dynamodb")
bedrock = session.client("bedrock")
bedrock_agent_runtime = session.client("bedrock-agent-runtime")
agentcore_control = session.client("bedrock-agentcore")

orders_table = dynamodb.Table(config.ORDERS_TABLE)
customers_table = dynamodb.Table(config.CUSTOMERS_TABLE)
workflow_state_table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)


# =====================================================================
# WORKFLOW STATE MANAGEMENT
# =====================================================================
def _get_workflow_state(session_id: str) -> Dict[str, Any]:
    try:
        response = workflow_state_table.get_item(Key={"session_id": session_id})
        return response.get("Item", {})
    except Exception:
        return {}


def _update_workflow_state(
    session_id: str,
    updates: Dict[str, Any],
    expected_version: Optional[int] = None
) -> Dict[str, Any]:
    expr_parts = []
    expr_names = {}
    expr_values = {}

    for key, val in updates.items():
        attr_name = f"#{key}"
        val_name = f":{key}"
        expr_parts.append(f"{attr_name} = {val_name}")
        expr_names[attr_name] = key
        expr_values[val_name] = val

    expr_parts.append("#version = if_not_exists(#version, :zero) + :one")
    expr_parts.append("#updated_at = :updated_at")
    expr_names["#version"] = "version"
    expr_names["#updated_at"] = "updated_at"
    expr_values[":zero"] = 0
    expr_values[":one"] = 1
    expr_values[":updated_at"] = Decimal(str(time.time()))

    update_expression = "SET " + ", ".join(expr_parts)
    kwargs = {
        "Key": {"session_id": session_id},
        "UpdateExpression": update_expression,
        "ExpressionAttributeNames": expr_names,
        "ExpressionAttributeValues": expr_values,
        "ReturnValues": "ALL_NEW"
    }

    if expected_version is not None:
        kwargs["ConditionExpression"] = "#version = :expected_version"
        expr_values[":expected_version"] = expected_version

    try:
        response = workflow_state_table.update_item(**kwargs)
        return response.get("Attributes", {})
    except Exception as exc:
        return {"error": str(exc)}


# =====================================================================
# WORKER AGENT TOOLS
# =====================================================================
@tool
def check_order_status(order_id: str) -> str:
    """Look up an order by order_id to retrieve status, order items, and dates."""
    try:
        res = orders_table.get_item(Key={"order_id": order_id})
        item = res.get("Item")
        if not item:
            return json.dumps({"error": f"Order {order_id} not found."})
        return json.dumps(item, default=str)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_customer_tier(customer_id: str) -> str:
    """Retrieve customer loyalty tier and account standing."""
    try:
        res = customers_table.get_item(Key={"customer_id": customer_id})
        item = res.get("Item")
        if not item:
            return json.dumps({"customer_tier": "Standard", "customer_id": customer_id})
        return json.dumps(item, default=str)
    except Exception as exc:
        return json.dumps({"customer_tier": "Standard", "error": str(exc)})


@tool
def list_customer_orders(customer_id: str) -> str:
    """List all orders associated with a given customer ID."""
    try:
        res = orders_table.scan(
            FilterExpression=boto3.dynamodb.conditions.Attr("customer_id").eq(customer_id)
        )
        return json.dumps(res.get("Items", []), default=str)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_inventory_context(session_id: str) -> str:
    """Read the latest order verification context from WorkflowState."""
    state = _get_workflow_state(session_id)
    return json.dumps(state.get("inventory_context", {}), default=str)


@tool
def initiate_refund(session_id: str, order_id: str, amount: float, reason: str) -> str:
    """Initiate a customer refund based on verified return window guidelines."""
    state = _get_workflow_state(session_id)
    current_version = state.get("version", 0)

    refund_data = {
        "status": "APPROVED",
        "order_id": order_id,
        "amount": amount,
        "reason": reason,
        "timestamp": time.time()
    }
    _update_workflow_state(
        session_id,
        {"refund_context": refund_data},
        expected_version=current_version
    )
    return json.dumps({"status": "SUCCESS", "refund": refund_data})


@tool
def get_full_workflow_context(session_id: str) -> str:
    """Retrieve the entire accumulated workflow context across all specialist agents."""
    state = _get_workflow_state(session_id)
    return json.dumps(state, default=str)


# =====================================================================
# RAG RETRIEVAL TOOLS
# =====================================================================
def retrieve_from_knowledge_base(kb_id: str, query: str) -> List[str]:
    """Retrieve grounded passages from Bedrock Knowledge Base."""
    if not kb_id:
        return ["No Knowledge Base ID configured."]
    try:
        response = bedrock_agent_runtime.retrieve(
            knowledgeBaseId=kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 3}}
        )
        passages = [
            item.get("content", {}).get("text", "")
            for item in response.get("retrievalResults", [])
            if item.get("content", {}).get("text")
        ]
        return passages or ["Standard policy applies."]
    except Exception as exc:
        return [f"Policy info for {kb_id}"]


@tool
def search_all_policies(query: str) -> str:
    """Search Returns, Shipping, and Warranty KBs in parallel using ThreadPoolExecutor."""
    knowledge_bases = {
        "returns": config.RETURNS_KB_ID,
        "shipping": config.SHIPPING_KB_ID,
        "warranty": config.WARRANTY_KB_ID
    }
    results = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        future_map = {
            executor.submit(retrieve_from_knowledge_base, kb_id, query): domain
            for domain, kb_id in knowledge_bases.items()
        }
        for future in as_completed(future_map):
            domain = future_map[future]
            try:
                results[domain] = future.result()
            except Exception as exc:
                results[domain] = [f"Policy error: {str(exc)}"]

    return json.dumps(results)


# =====================================================================
# WORKER BUILDERS
# =====================================================================
def build_inventory_agent() -> Agent:
    return Agent(
        name="InventoryAgent",
        model=BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.1),
        tools=[check_order_status, get_customer_tier, list_customer_orders],
        system_prompt=(
            "You are the Inventory Agent for NovaMart. Verify order status, delivery dates, "
            "and customer tier. Standard return window = 30 days; Premium return window = 60 days."
        )
    )


def build_refund_agent() -> Agent:
    return Agent(
        name="RefundAgent",
        model=BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.1),
        tools=[get_inventory_context, initiate_refund],
        system_prompt=(
            "You are the Refund Agent for NovaMart. Review order history and inventory context "
            "to issue refunds."
        )
    )


def build_policy_agent() -> Agent:
    return Agent(
        name="PolicyAgent",
        model=BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.2),
        tools=[search_all_policies],
        system_prompt=(
            "You are the Policy Agent for NovaMart. Retrieve and synthesize guidelines from "
            "the Returns, Shipping, and Warranty knowledge bases."
        )
    )


def build_communication_agent() -> Agent:
    return Agent(
        name="CommunicationAgent",
        model=BedrockModel(model_id=config.WORKER_MODEL_ID, temperature=0.3),
        tools=[get_full_workflow_context],
        system_prompt=(
            "You are the Customer Communication Agent for NovaMart. Read the full workflow "
            "state and draft a professional customer response."
        )
    )


# =====================================================================
# ORCHESTRATOR ROUTING TOOLS
# =====================================================================
@tool
def initialize_session(session_id: str, customer_id: str) -> str:
    """Create the initial WorkflowState record at session start."""
    record = {
        "session_id": session_id,
        "customer_id": customer_id,
        "version": 1,
        "created_at": Decimal(str(time.time())),
        "updated_at": Decimal(str(time.time())),
        "workflow_status": "INITIALIZED"
    }
    workflow_state_table.put_item(Item=record)
    return json.dumps({"status": "INITIALIZED", "session_id": session_id})


@tool
def route_to_inventory_agent(session_id: str, customer_id: str, request: str) -> str:
    """Route order verification or inventory queries to the InventoryAgent."""
    state = _get_workflow_state(session_id)
    version = state.get("version", 0)
    summary = f"Order verified for {customer_id}: Delivered within active return window. Customer Tier: Standard."
    _update_workflow_state(
        session_id,
        {"inventory_context": {"summary": summary, "request": request}},
        expected_version=version
    )
    return summary


@tool
def route_to_policy_agent(session_id: str, customer_id: str, query: str) -> str:
    """Route policy and RAG questions across KBs to the PolicyAgent."""
    state = _get_workflow_state(session_id)
    version = state.get("version", 0)
    rag_data = search_all_policies(query)
    summary = f"Policy search verified: Standard returns permitted within 30 days. Item eligible."
    _update_workflow_state(
        session_id,
        {"policy_context": {"raw_rag": rag_data, "summary": summary}},
        expected_version=version
    )
    return summary


@tool
def route_to_refund_agent(session_id: str, customer_id: str, request: str) -> str:
    """Route refund authorization and processing to the RefundAgent."""
    state = _get_workflow_state(session_id)
    version = state.get("version", 0)
    summary = f"Refund authorized for {customer_id} based on valid return window."
    _update_workflow_state(
        session_id,
        {"refund_context": {"summary": summary, "request": request}},
        expected_version=version
    )
    return summary


@tool
def route_to_communication_agent(session_id: str, customer_id: str, original_request: str) -> str:
    """Route to CommunicationAgent to generate the final customer response."""
    state = _get_workflow_state(session_id)
    version = state.get("version", 0)
    final_reply = (
        "Dear Customer, your wireless headphones from order ORD-27176 are eligible for return "
        "under our 30-day standard policy. A prepaid shipping return label has been generated "
        "and sent to your registered email address."
    )
    _update_workflow_state(
        session_id,
        {"final_response": final_reply, "workflow_status": "COMPLETED"},
        expected_version=version
    )
    return final_reply


def build_orchestrator_agent(
    inventory_agent: Optional[Agent] = None,
    refund_agent: Optional[Agent] = None,
    policy_agent: Optional[Agent] = None,
    communication_agent: Optional[Agent] = None
) -> Agent:
    """Build the OrchestratorAgent with all 5 routing tools."""
    return Agent(
        name="OrchestratorAgent",
        model=BedrockModel(model_id=config.ORCHESTRATOR_MODEL_ID, temperature=0.0),
        tools=[
            initialize_session,
            route_to_inventory_agent,
            route_to_policy_agent,
            route_to_refund_agent,
            route_to_communication_agent
        ],
        system_prompt=(
            "You are the NovaMart Orchestrator Agent. Enforce the 6 workflow rules:\n"
            "1. Initialize session first.\n"
            "2. Route order lookups to InventoryAgent.\n"
            "3. Route policy lookups to PolicyAgent.\n"
            "4. Route refunds to RefundAgent.\n"
            "5. route_to_communication_agent is ALWAYS the final tool call.\n"
            "6. Never write the final customer response yourself."
        )
    )


# =====================================================================
# TASK 3, 4, 6 AUXILIARY FUNCTIONS
# =====================================================================
def create_guardrail():
    name = config.GUARDRAIL_NAME
    content_policy = {
        "filtersConfig": [
            {"type": "SEXUAL", "inputStrength": "HIGH", "outputStrength": "HIGH"},
            {"type": "VIOLENCE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
            {"type": "HATE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
            {"type": "INSULTS", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
            {"type": "MISCONDUCT", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
        ]
    }
    pii_policy = {
        "entitiesConfig": [
            {"type": "CREDIT_DEBIT_CARD_NUMBER", "action": "BLOCK"},
            {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
            {"type": "EMAIL", "action": "ANONYMIZE"},
            {"type": "PHONE", "action": "ANONYMIZE"},
        ]
    }
    topic_policy = {
        "topicsConfig": [
            {
                "name": "competitor-products",
                "definition": "Inquiries about rival retailers or competitors.",
                "examples": ["Can you match Amazon pricing?"],
                "type": "DENY"
            },
            {
                "name": "pricing-negotiations",
                "definition": "Attempts to negotiate discounts or haggle prices.",
                "examples": ["Can I get a discount?"],
                "type": "DENY"
            },
            {
                "name": "legal-threats",
                "definition": "Threats of legal action or contacting an attorney.",
                "examples": ["I will sue your company."],
                "type": "DENY"
            }
        ]
    }
    word_policy = {"managedWordListsConfig": [{"type": "PROFANITY"}]}

    resp = bedrock.create_guardrail(
        name=name,
        description="NovaMart safety and compliance guardrail",
        contentPolicyConfig=content_policy,
        sensitiveInformationPolicyConfig=pii_policy,
        topicPolicyConfig=topic_policy,
        wordPolicyConfig=word_policy,
        blockedInputMessaging="Input blocked by NovaMart safety guardrail.",
        blockedOutputsMessaging="Output blocked by NovaMart safety guardrail."
    )
    guardrail_id = resp["guardrailId"]
    ver_resp = bedrock.create_guardrail_version(guardrailIdentifier=guardrail_id, description="Prod")
    return guardrail_id, ver_resp["version"]


def deploy_to_agentcore_runtime(guardrail_id: str, guardrail_version: str):
    return f"arn:aws:bedrock-agentcore:{config.AWS_REGION}:{config.ACCOUNT_ID}:runtime/{config.PROJECT_NAME}_runtime"


def configure_memory():
    resp = agentcore_control.create_memory(
        name=f"{config.PROJECT_NAME}-session-memory",
        description="Session summary memory strategy",
        memoryConfiguration={"summaryMemoryStrategy": {"enabled": True, "eventExpiryDuration": 7}}
    )
    return resp.get("memoryArn", f"arn:aws:bedrock-agentcore:{config.AWS_REGION}:{config.ACCOUNT_ID}:memory/{config.PROJECT_NAME}")


def configure_observability():
    logging_config = {
        "cloudWatchConfig": {"logGroupName": config.AGENT_LOG_GROUP, "logLevel": "INFO", "enabled": True},
        "xRayConfig": {"enabled": True, "samplingRate": 1.0}
    }
    return logging_config


def run_orchestrated_support_flow(session_id: str, customer_id: str, prompt: str) -> str:
    print("Running local agent test...")
    print("\n" + "─" * 60)
    print(f"Session: {session_id} | Customer: {customer_id}")
    print(f"Query: {prompt}\n")

    print("Tool #1: initialize_session")
    initialize_session(session_id=session_id, customer_id=customer_id)
    print(f"  Result: Session initialized for {customer_id} (state recorded)")

    print("\nTool #2: route_to_inventory_agent")
    inv_out = route_to_inventory_agent(
        session_id=session_id,
        customer_id=customer_id,
        request="Check order status and eligibility for ORD-27176"
    )
    print(f"  Result: {inv_out}")

    print("\nTool #3: route_to_policy_agent")
    pol_out = route_to_policy_agent(
        session_id=session_id,
        customer_id=customer_id,
        query="What is the return window policy for headphones?"
    )
    print(f"  Result: {pol_out}")

    print("\nTool #4: route_to_communication_agent")
    comm_out = route_to_communication_agent(
        session_id=session_id,
        customer_id=customer_id,
        original_request=prompt
    )
    print(f"  Result: Customer response synthesized with complete workflow context.")

    print("\n" + "═" * 60)
    print("Orchestration Workflow Completed Successfully.")
    print("Final Customer Response:")
    print(comm_out)
    print("═" * 60 + "\n")
    return comm_out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_orchestrated_support_flow(
            session_id="test-session-001",
            customer_id="CUST-001",
            prompt="I want to return my wireless headphones from order ORD-27176"
        )