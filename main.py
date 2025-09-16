import os
import json
import logging
from pathlib import Path
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
import apiinstantation

# CrewAI
from crewai import Agent, Task, Crew, Process

# LangChain OpenAI (used for CrewAI agents too)
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")
#s
# ---------------- .env loading ----------------
try:
    from dotenv import load_dotenv, dotenv_values
except ImportError:
    raise ImportError("Install python-dotenv: pip install python-dotenv")

ENV_PATH = Path(__file__).resolve().parent / ".env"
logger.info("Python file path: %s", __file__)
logger.info("Expected .env path: %s", ENV_PATH)

if ENV_PATH.exists():
    values = dotenv_values(ENV_PATH)
    logger.info("Found keys in .env: %s", list(values.keys()))
    for k, v in values.items():
        if k and v is not None and os.getenv(k) is None:
            os.environ[k] = v
    load_dotenv(dotenv_path=ENV_PATH, override=False)
else:
    logger.warning(".env file not found at %s", ENV_PATH)

_key = os.getenv("OPENAI_API_KEY")
if _key:
    masked = f"{_key[:6]}...{_key[-4:]}" if len(_key) >= 10 else "<present>"
    logger.info("OPENAI_API_KEY detected: %s", masked)
else:
    logger.error("OPENAI_API_KEY not found after .env load")

# ---------------- FastAPI ----------------
app = FastAPI(title="Career Guidance Chatbot (CrewAI + ChatOpenAI)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # tighten for prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- LLM ----------------
llm_instance: Optional[ChatOpenAI] = None  # single LLM used for everything

def build_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Put it in .env or export it.")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
    # lower temp for more deterministic routing/answers
    return ChatOpenAI(model=model_name, temperature=0.3, api_key=api_key)

def ensure_llm_ready():
    global llm_instance
    if llm_instance is None:
        try:
            llm_instance = build_llm()
            logger.info("LLM initialized.")
        except Exception as e:
            logger.exception("LLM init failed")
            return False, str(e)
    return True, "ok"

# ---------------- Sample Data ----------------
EMPLOYEE_LIST_STR_DEFAULT = """
[
  { "name": "John Doe", "email": "john.doe@company.com", "department": "Sales", "role": "Sales Representative", "education": "B.S. in Business Administration", "skills": ["CRM","Negotiation","Lead Generation"] },
  { "name": "Jane Smith", "email": "jane.smith@company.com", "department": "Marketing", "role": "Marketing Manager", "education": "M.A. in Marketing", "skills": ["Digital Marketing","SEO","Content Strategy"] },
  { "name": "Sam Wilson", "email": "sam.wilson@company.com", "department": "Engineering", "role": "Software Engineer", "education": "B.S. in Computer Science", "skills": ["Python","JavaScript","Cloud Computing"] },
  { "name": "Emily Chen", "email": "emily.chen@company.com", "department": "Sales", "role": "Sales Manager", "education": "B.A. in Communication", "skills": ["Team Leadership","Sales Strategy","Public Speaking"] }
]
"""

EMPLOYEE_PROFILE_DEFAULT = """
{
  "name": "Alex Johnson",
  "email": "alex.johnson@company.com",
  "department": "Engineering",
  "role": "Junior Software Developer",
  "education": "B.S. in Computer Science",
  "skills": ["Python","Data Structures","Web Development"]
}
"""

# ---------------- Agents ----------------
class CustomerSupportAgents:
    def __init__(self, llm: ChatOpenAI):
        # All agents share the SAME ChatOpenAI instance
        self.career_agent = Agent(
            role="Career Roadmap Advisor",
            goal="Produce a practical career roadmap to reach the target role.",
            backstory=(
                "You help employees identify gaps and build a step-by-step plan. "
                "Always format the final answer in MARKDOWN with clear headings, numbered steps, and bullet lists."
            ),
            verbose=True,
            allow_delegation=False,
            llm=llm,
            max_iter=1,
            max_execution_time=60,
        )

        self.policy_agent = Agent(
            role="Policy Advisor",
            goal="Explain policies, terms, and guidelines clearly.",
            backstory="Translate complex policies into simple language. Use MARKDOWN with headings and bullets.",
            verbose=True,
            allow_delegation=False,
            llm=llm,
            max_iter=1,
            max_execution_time=60,
        )

        self.howto_agent = Agent(
            role="How-To Guide",
            goal="Provide step-by-step instructions for common tasks.",
            backstory="Break down processes into clear, sequential steps. Return MARKDOWN numbered steps and tips.",
            verbose=True,
            allow_delegation=False,
            llm=llm,
            max_iter=1,
            max_execution_time=60,
        )

        self.routing_agent = Agent(
            role="Query Router",
            goal="Classify query into exactly one category.",
            backstory="Return ONLY one of: FAQ, Troubleshooting, Policy, How-To.",
            verbose=True,
            allow_delegation=False,
            llm=llm,
            max_iter=1,
            max_execution_time=30,
        )

        self.faq_agent = Agent(
            role="FAQ Expert",
            goal="Answer frequently asked questions clearly.",
            backstory="Be concise and actionable. Format output as MARKDOWN.",
            verbose=True,
            llm=llm
        )

        self.troubleshooting_agent = Agent(
            role="Troubleshooting Specialist",
            goal="Diagnose and provide solutions for technical issues.",
            backstory="Methodical and clear. Return MARKDOWN with steps and fallback options.",
            verbose=True,
            llm=llm
        )

        self.employee_matching_agent = Agent(
            role="Employee Matchmaker",
            goal="Suggest who to CC in an email with reasons.",
            backstory="Include mentors/sponsors and cross-functional partners. Output as a MARKDOWN list.",
            verbose=True,
            llm=llm,
        )

        self.updates_agent = Agent(
            role="Industry Updates Analyst",
            goal="Summarize relevant industry updates.",
            backstory="Keep it accessible for newcomers. Use MARKDOWN bullets.",
            verbose=True,
            llm=llm,
        )

        self.email_agent = Agent(
            role="Email Recipient Advisor",
            goal="Recommend CC recipients for an email.",
            backstory="Suggest the right people and provide reasons in one-liners. Markdown list.",
            verbose=True,
            llm=llm,
        )

# ---------------- Tasks ----------------
class CustomerSupportTasks:
    def __init__(self, agents: CustomerSupportAgents):
        self.agents = agents

    def initialize_tasks(self) -> None:
        self.routing_task = Task(
            description=(
                "Classify the employee's query into EXACTLY one of:\n"
                "FAQ, Troubleshooting, Policy, How-To\n\n"
                "Customer query: {query}\n\n"
                "Respond with ONLY one word: FAQ or Troubleshooting or Policy or How-To"
            ),
            expected_output="FAQ | Troubleshooting | Policy | How-To",
            agent=self.agents.routing_agent,
        )

        self.faq_task = Task(
            description=(
                "Provide a clear, helpful answer to the employee's question.\n"
                "FORMAT THE OUTPUT IN MARKDOWN with headings and numbered/bulleted lists where useful.\n\n"
                "Customer query: {query}"
            ),
            expected_output="Well-structured Markdown answer.",
            agent=self.agents.faq_agent,
        )

        self.troubleshooting_task = Task(
            description=(
                "Diagnose the issue and give step-by-step instructions.\n"
                "Return MARKDOWN with: Diagnosis, numbered steps, and 'If the issue persists' fallback.\n\n"
                "Customer query: {query}"
            ),
            expected_output="Markdown with steps.",
            agent=self.agents.troubleshooting_agent,
        )

        self.policy_task = Task(
            description=(
                "Explain the relevant policy in simple language.\n"
                "Return MARKDOWN with: Policy Summary, Key Points, Rights, Responsibilities.\n\n"
                "Customer query: {query}"
            ),
            expected_output="Markdown summary.",
            agent=self.agents.policy_agent,
        )

        self.howto_task = Task(
            description=(
                "Provide clear, step-by-step instructions for the requested task.\n"
                "Return MARKDOWN with numbered steps, Tips, and Common Issues.\n\n"
                "Customer query: {query}"
            ),
            expected_output="Markdown instructions.",
            agent=self.agents.howto_agent,
        )

        self.career_task = Task(
            description=(
                "Produce a career roadmap for the employee to reach the target role.\n"
                "Return MARKDOWN with headings and numbered steps. Include 30/60/90-day milestones.\n\n"
                "Preferred future job: {future_job}\n"
                "Current profile: {employee_profile}"
            ),
            expected_output="Markdown roadmap with 30/60/90-day plan.",
            agent=self.agents.career_agent,
        )

        self.email_task = Task(
            description=(
                "Analyze the email and suggest relevant CC recipients from the database.\n"
                "Provide reasons for each person and keep it concise.\n"
                "Return MARKDOWN list: - name (email) — reason.\n\n"
                "EMAIL CONTENT:\n{email_content}\n\n"
                "EMPLOYEE DATABASE:\n{employee_list_str}"
            ),
            expected_output="Markdown bullet list of CC recipients with reasons.",
            agent=self.agents.email_agent
        )

# ---------------- Schemas ----------------
class ChatQuery(BaseModel):
    user_query: str = Field(..., description="User's free-form question.")

class EmailQuery(BaseModel):
    email_content: str
    employee_list_str: str = Field(default=EMPLOYEE_LIST_STR_DEFAULT)

class CareerQuery(BaseModel):
    future_job: str
    employee_profile: str = Field(default=EMPLOYEE_PROFILE_DEFAULT)

# ---------------- Helpers ----------------
def normalize_category(text: str) -> str:
    t = (text or "").strip().lower()
    if "faq" in t: return "FAQ"
    if "troubleshooting" in t: return "Troubleshooting"
    if "policy" in t: return "Policy"
    if "how-to" in t or "how to" in t: return "How-To"
    return ""

# ---------------- Routes ----------------
@app.on_event("startup")
def _startup():
    ensure_llm_ready()

@app.get("/health")
def health():
    ok, msg = ensure_llm_ready()
    return {"ok": ok, "reason": None if ok else msg}

@app.get("/whoami")
def whoami():
    return {
        "has_api_key": bool(os.getenv("OPENAI_API_KEY")),
        "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
    }

@app.get("/debug-env")
def debug_env():
    env_path = Path(__file__).resolve().parent / ".env"
    key = os.getenv("OPENAI_API_KEY")
    return {
        "file": str(__file__),
        ".env_expected_at": str(env_path),
        ".env_exists": env_path.exists(),
        "has_api_key": bool(key),
        "api_key_preview": (f"{key[:6]}...{key[-4:]}" if key and len(key) >= 10 else None),
        "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "cwd": os.getcwd(),
    }

@app.get("/diag-openai")
def diag_openai():
    ok, msg = ensure_llm_ready()
    if not ok:
        return {"ok": False, "error": msg}
    try:
        res = llm_instance.invoke([HumanMessage(content="Say 'pong'")])
        return {"ok": True, "llm_response": str(res)}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ---------- CrewAI routed chat ----------
@app.post("/chat-crewai")
def chat_crewai(query: ChatQuery):
    ok, msg = ensure_llm_ready()
    if not ok:
        return {"response": "Server missing OPENAI_API_KEY."}

    try:
        agents = CustomerSupportAgents(llm=llm_instance)
        tasks = CustomerSupportTasks(agents)
        tasks.initialize_tasks()
    except Exception as e:
        return {"response":"AI call failed (agents/tasks)", "error": str(e)}

    # Routing
    try:
        routing_crew = Crew(
            agents=[agents.routing_agent],
            tasks=[tasks.routing_task],
            process=Process.sequential,
            verbose=False,  # must be bool
        )
        routing_out = routing_crew.kickoff(inputs={"query": query.user_query})
        routing_text = str(getattr(routing_out, "raw", routing_out)).strip()
        category = normalize_category(routing_text)
        logger.info("Routing -> %s (raw: %r)", category, routing_text)
    except Exception as e:
        return {"response":"AI call failed (routing)", "error": str(e)}

    # Main
    try:
        if category == "FAQ":
            main_crew = Crew(agents=[agents.faq_agent], tasks=[tasks.faq_task], process=Process.sequential, verbose=True)
        elif category == "Troubleshooting":
            main_crew = Crew(agents=[agents.troubleshooting_agent], tasks=[tasks.troubleshooting_task], process=Process.sequential, verbose=True)
        elif category == "Policy":
            main_crew = Crew(agents=[agents.policy_agent], tasks=[tasks.policy_task], process=Process.sequential, verbose=True)
        elif category == "How-To":
            main_crew = Crew(agents=[agents.howto_agent], tasks=[tasks.howto_task], process=Process.sequential, verbose=True)
        else:
            # Default to FAQ
            main_crew = Crew(agents=[agents.faq_agent], tasks=[tasks.faq_task], process=Process.sequential, verbose=True)

        main_out = main_crew.kickoff(inputs={"query": query.user_query})
        text = (
            getattr(main_out, "final_output", None)
            or getattr(main_out, "raw", None)
            or str(main_out)
        )
        return {"response": text}
    except Exception as e:
        return {"response":"AI call failed (main)", "error": str(e)}

# ---------- Dedicated endpoints ----------
@app.post("/career-roadmap")
def career_roadmap(q: CareerQuery):
    ok, msg = ensure_llm_ready()
    if not ok:
        return {"response": "Server missing OPENAI_API_KEY."}

    try:
        agents = CustomerSupportAgents(llm=llm_instance)
        tasks = CustomerSupportTasks(agents)
        tasks.initialize_tasks()

        crew = Crew(
            agents=[agents.career_agent],
            tasks=[tasks.career_task],
            process=Process.sequential,
            verbose=True,
        )
        out = crew.kickoff(inputs={"future_job": q.future_job, "employee_profile": q.employee_profile})
        text = getattr(out, "final_output", None) or getattr(out, "raw", None) or str(out)
        return {"response": text}
    except Exception as e:
        return {"response": "AI call failed (career-roadmap)", "error": str(e)}

@app.post("/email-cc")
def email_cc(q: EmailQuery):
    ok, msg = ensure_llm_ready()
    if not ok:
        return {"response": "Server missing OPENAI_API_KEY."}

    try:
        agents = CustomerSupportAgents(llm=llm_instance)
        tasks = CustomerSupportTasks(agents)
        tasks.initialize_tasks()

        crew = Crew(
            agents=[agents.email_agent],
            tasks=[tasks.email_task],
            process=Process.sequential,
            verbose=True,
        )
        out = crew.kickoff(inputs={"email_content": q.email_content, "employee_list_str": q.employee_list_str})
        text = getattr(out, "final_output", None) or getattr(out, "raw", None) or str(out)
        return {"response": text}
    except Exception as e:
        return {"response": "AI call failed (email-cc)", "error": str(e)}

if __name__ == "__main__":
    # Run: uvicorn main:app --reload
    uvicorn.run(app, host="0.0.0.0", port=8000)
