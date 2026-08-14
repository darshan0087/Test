import os
import subprocess
import json
import requests


class GitAssistant:
    """
    GitAssistant handles automated git operations including staging,
    generating smart commit messages via LLM (Groq), committing,
    pushing to remote repositories, and providing daily change summaries.
    """

    def __init__(self, repo_path: str = ".", groq_api_key: str = None):
        self.repo_path = os.path.abspath(repo_path)
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.groq_url = "https://api.groq.com/openai/v1/chat/completions"

    def _run_git(self, args: list) -> tuple[bool, str]:
        """Helper method to run git CLI commands inside the repo directory."""
        try:
            result = subprocess.run(
                ["git"] + args,
                cwd=self.repo_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True
            )
            return True, result.stdout.strip()
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.strip() or e.stdout.strip()
            return False, error_msg

    def is_git_repo(self) -> bool:
        """Check if the current directory is a valid git repository."""
        success, _ = self._run_git(["rev-parse", "--is-inside-work-tree"])
        return success

    def get_diff(self, staged_only: bool = True) -> str:
        """Get the current code diff."""
        cmd = ["diff", "--cached"] if staged_only else ["diff"]
        success, diff_text = self._run_git(cmd)
        return diff_text if success else ""

    def get_status(self) -> str:
        """Get git status output."""
        success, status_text = self._run_git(["status", "--short"])
        return status_text if success else ""

    def stage_all(self) -> tuple[bool, str]:
        """Stage all modified and untracked files (git add .)."""
        return self._run_git(["add", "."])

    def generate_commit_message(self, diff_text: str) -> str:
        """
        Sends the git diff to Groq LLM to generate a clean, 
        standardized git commit message.
        """
        if not diff_text.strip():
            return "Chore: routine code updates and minor fixes"

        if not self.groq_api_key:
            raise ValueError("Groq API key is missing. Set GROQ_API_KEY environment variable.")

        system_prompt = (
            "You are an expert developer assistant. Analyze the provided git diff "
            "and write a concise, conventional commit message (e.g., feat:, fix:, refactor:, docs:, chore:). "
            "Return ONLY the commit message text. Do not wrap in quotes or add extra explanation."
        )

        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Git Diff:\n{diff_text[:4000]}"}  # Truncate if diff is huge
            ],
            "temperature": 0.2
        }

        try:
            response = requests.post(self.groq_url, headers=headers, json=payload, timeout=10)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]["content"].strip()
            return message
        except Exception as e:
            print(f"[Warning] Failed to generate message via LLM: {e}")
            return "Update: automated commit by Jarvis"

    def commit(self, message: str) -> tuple[bool, str]:
        """Executes git commit with the given message."""
        return self._run_git(["commit", "-m", message])

    def push(self) -> tuple[bool, str]:
        """Pushes current branch to default remote (origin)."""
        return self._run_git(["push"])

    def auto_commit_and_push(self, custom_message: str = None) -> dict:
        """
        High-level pipeline: Stage -> Draft Message -> Commit -> Push.
        This is the main function Jarvis triggers when you say "Push my code".
        """
        if not self.is_git_repo():
            return {"status": "error", "message": "Directory is not a valid Git repository."}

        # Step 1: Stage all changes
        add_ok, add_out = self.stage_all()
        if not add_ok:
            return {"status": "error", "message": f"Failed to stage files: {add_out}"}

        # Step 2: Check if there is anything to commit
        diff = self.get_diff(staged_only=True)
        if not diff:
            return {"status": "info", "message": "No changes detected to commit."}

        # Step 3: Draft Commit Message
        if custom_message:
            commit_msg = custom_message
        else:
            commit_msg = self.generate_commit_message(diff)

        # Step 4: Commit
        commit_ok, commit_out = self.commit(commit_msg)
        if not commit_ok:
            return {"status": "error", "message": f"Commit failed: {commit_out}"}

        # Step 5: Push
        push_ok, push_out = self.push()
        if not push_ok:
            return {
                "status": "warning", 
                "message": f"Committed locally as '{commit_msg}', but push failed: {push_out}"
            }

        return {
            "status": "success",
            "commit_message": commit_msg,
            "message": "Successfully committed and pushed code to GitHub!"
        }

    def summarize_today_changes(self) -> str:
        """Session Recall feature: Summarizes today's commits."""
        success, logs = self._run_git(["log", "--since=midnight", "--oneline"])
        if not success or not logs.strip():
            return "No commits logged today yet."
        return f"Commits made today:\n{logs}"