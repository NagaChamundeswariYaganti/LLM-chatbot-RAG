"""
Business system integrations for the Virtual Chatbot
Demonstrates Slack, CRM, workflow automation, and analytics
"""

import os
import json
from typing import Dict, Any, Optional
from chatbot import BusinessChatbot


class SlackIntegration:
    """Slack bot integration"""
    
    def __init__(self, chatbot: BusinessChatbot, slack_token: Optional[str] = None):
        self.chatbot = chatbot
        self.slack_token = slack_token or os.getenv("SLACK_BOT_TOKEN")
        # Production: from slack_sdk import WebClient
        # self.client = WebClient(token=self.slack_token)
    
    def handle_message(self, event: Dict[str, Any]) -> str:
        """Handle incoming Slack message"""
        user_message = event.get("text", "")
        result = self.chatbot.chat(user_message)
        # Production: self.client.chat_postMessage(channel=event["channel"], text=result["response"])
        return result["response"]


class CRMIntegration:
    """CRM integration for customer context"""
    
    def __init__(self, chatbot: BusinessChatbot, crm_api_url: Optional[str] = None):
        self.chatbot = chatbot
        self.crm_api_url = crm_api_url or os.getenv("CRM_API_URL")
    
    def get_customer_context(self, customer_id: str) -> Dict[str, Any]:
        """Retrieve customer data from CRM"""
        # Production: import requests
        # return requests.get(f"{self.crm_api_url}/customers/{customer_id}").json()
        return {"customer_id": customer_id, "name": "John Doe", "status": "active"}
    
    def chat_with_context(self, user_input: str, customer_id: str) -> Dict[str, Any]:
        """Chat with customer context"""
        customer = self.get_customer_context(customer_id)
        context = f"Customer: {customer['name']}, Status: {customer['status']}"
        return self.chatbot.chat(f"{context}\n\n{user_input}")


class WorkflowAutomation:
    """Workflow automation using chatbot"""
    
    def __init__(self, chatbot: BusinessChatbot):
        self.chatbot = chatbot
        self.workflows = {}
    
    def create_workflow(self, name: str, steps: list, trigger: str):
        """Create automated workflow"""
        self.workflows[name] = {"steps": steps, "trigger": trigger, "status": "active"}
    
    def execute(self, workflow_name: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute workflow"""
        if workflow_name not in self.workflows:
            return {"error": f"Workflow '{workflow_name}' not found"}
        
        results = []
        for step in self.workflows[workflow_name]["steps"]:
            prompt = f"Execute: {step}\nContext: {json.dumps(context)}"
            result = self.chatbot.chat(prompt, department="Ops")
            results.append({"step": step, "result": result["response"]})
        
        return {"workflow": workflow_name, "status": "completed", "results": results}


class AnalyticsCollector:
    """Collect chatbot usage analytics"""
    
    def __init__(self, chatbot: BusinessChatbot):
        self.chatbot = chatbot
        self.metrics = {"total_messages": 0, "departments": {}, "topics": {}}
    
    def track(self, department: Optional[str] = None, topic: Optional[str] = None):
        """Track interaction"""
        self.metrics["total_messages"] += 1
        if department:
            self.metrics["departments"][department] = self.metrics["departments"].get(department, 0) + 1
        if topic:
            self.metrics["topics"][topic] = self.metrics["topics"].get(topic, 0) + 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get analytics summary"""
        history = self.chatbot.get_conversation_history()
        return {
            **self.metrics,
            "conversation_count": len(history),
            "unique_days": len(set(entry["timestamp"].split("T")[0] for entry in history))
        }


def demo():
    """Demonstrate integrations"""
    chatbot = BusinessChatbot(llm_provider="openai", model_name="gpt-3.5-turbo")
    
    print("Slack Integration:")
    slack = SlackIntegration(chatbot)
    response = slack.handle_message({"text": "What are Q4 sales?", "channel": "C123"})
    print(f"  Response: {response[:80]}...\n")
    
    print("CRM Integration:")
    crm = CRMIntegration(chatbot)
    result = crm.chat_with_context("What was my last order?", "12345")
    print(f"  Response: {result['response'][:80]}...\n")
    
    print("Workflow Automation:")
    workflow = WorkflowAutomation(chatbot)
    workflow.create_workflow("onboarding", ["Send email", "Create accounts"], "new_employee")
    result = workflow.execute("onboarding", {"name": "Jane", "dept": "Engineering"})
    print(f"  Status: {result['status']}\n")
    
    print("Analytics:")
    analytics = AnalyticsCollector(chatbot)
    analytics.track(department="HR", topic="onboarding")
    analytics.track(department="Sales", topic="pricing")
    print(f"  {analytics.get_summary()}")


if __name__ == "__main__":
    demo()
