"""Clean raw resume / JD text: fix glued words, normalise bullets and spacing."""
import re

# CamelCase words that are real names, so they must NOT be split
PROTECTED = {
    "javascript", "typescript", "postgresql", "mysql", "nosql", "github", "gitlab",
    "pytorch", "tensorflow", "numpy", "scipy", "opencv", "mongodb", "dynamodb",
    "powerpoint", "powerbi", "sharepoint", "devops", "fastapi", "graphql", "bigquery",
    "sagemaker", "linkedin", "wordpress", "jquery", "ios", "macos", "autocad",
    "solidworks", "quickbooks", "rabbitmq", "reactjs", "nodejs", "vuejs", "angularjs",
    "nextjs", "langchain", "hubspot", "openai", "matlab", "scikit-learn", "xgboost",
    "lightgbm", "pyspark", "kubernetes", "jenkins", "tableau", "salesforce",
}
GLUE = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")   # between 'sP' in 'HighlightsProficient'
BULLETS = re.compile(r"[•●▪■◦\u2022\uf0b7]")


def _unglue(token: str) -> str:
    core = re.sub(r"[^\w\-]", "", token).lower()
    if core in PROTECTED:
        return token
    return GLUE.sub(" ", token)


def clean(text: str) -> str:
    if not text:
        return ""
    text = BULLETS.sub("\n", str(text))                      # bullets -> line breaks
    text = re.sub(r"([,;|])(?=\S)", r"\1 ", text)            # 'Python,Java' -> 'Python, Java'
    text = " ".join(_unglue(t) for t in text.split(" "))     # keep newlines, fix glued words
    text = re.sub(r"[ \t]+", " ", text)                      # collapse spaces, NOT newlines
    text = re.sub(r"\n\s*\n+", "\n", text)                   # collapse blank lines
    return text.strip()