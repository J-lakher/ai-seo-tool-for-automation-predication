from typing import List, Dict
import textwrap

def build_content_brief(primary: str, secondary: List[str], intent: str, audience: str) -> Dict:
    outline = [
        {"h2":"What is " + primary, "h3":["Definition","Why it matters"]},
        {"h2": primary + " vs alternatives", "h3":["Comparison","When to use"]},
        {"h2":"How " + primary + " works", "h3":["Key concepts","Common workflows"]},
        {"h2":"Best practices for " + primary, "h3":["Do's and don'ts"]},
        {"h2":"Getting started", "h3":["Checklist","Quick wins"]},
        {"h2":"Advanced " + primary, "h3":["Case study","Metrics and KPIs"]},
        {"h2":"Resources", "h3":["Tools","Courses","Communities"]}
    ]
    return {
        "primary": primary,
        "secondary": secondary,
        "intent": intent,
        "audience": audience,
        "outline": outline,
        "word_target": 1200
    }

def ai_write_article(brief: Dict, word_goal: int, openai_key: str) -> str:
    if not openai_key:
        # Offline simple draft from brief
        parts = [f"# {brief['primary']}\n"]
        for sec in brief["outline"]:
            parts.append(f"## {sec['h2']}\n")
            for h3 in sec["h3"]:
                parts.append(f"### {h3}\n")
                parts.append(textwrap.fill("Write clear guidance here. Keep sentences short. Provide steps and examples.", 100) + "\n")
        return "\n".join(parts)[:word_goal*6]
    # Use OpenAI if key present
    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        prompt = f"Write a structured article of about {word_goal} words for this brief:\n{brief}"
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            temperature=0.3,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return "AI generation failed. " + str(e)
