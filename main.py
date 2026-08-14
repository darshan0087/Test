import os
import subprocess
import json
import requests


class TokenGuardedGitAssistant:
    """
    A Git Assistant with strict token-budget protections.
    Prevents large diffs, datasets, and lockfiles from blowing up LLM context/costs.
    """

    # Files to completely ignore during diff generation to save tokens
    EXCLUDE_PATTERNS = [
        ":!*.json", ":!*.csv", ":!*.tsv", ":!*.parquet",
        ":!*.pt", ":!*.pth", ":!*.onnx", ":!*.bin", ":!*.h5",
        ":!*.ipynb", ":!package-lock.json", ":!poetry.lock", ":!yarn.lock", ":!Cargo.lock"
    ]

    def __init__(
        self, 
        repo_path: str = ".", 
        groq_api_key: str = None, 
        max_diff_chars: int = 2500,  # ~500–600 tokens budget max for diff
        model_name: str = "llama-3.1-8b-instant"  # Fastest & cheapest model
    ):
        self.repo_path = os.path.abspath(repo_path)
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.groq_url = "https://api.groq.com/openai/v1/chat/completions"
        self.max_diff_chars = max_diff_chars
        self.model_name = model_name

    def _run_git(self, args: list) -> tuple[bool, str]:
        """Runs a git command inside the target repo directory."""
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
        """Verifies if directory is a valid git repository."""
        success, _ = self._run_git(["rev-parse", "--is-inside-work-tree"])
        return success

    def is_first_commit(self) -> bool:
        """Checks if repo has zero commits (brand new repo)."""
        success, _ = self._run_git(["rev-parse", "HEAD"])
        return not success

    def stage_all(self) -> tuple[bool, str]:
        """Stages all changes."""
        return self._run_git(["add", "."])

    # Correct
    def get_safe_diff(self) -> tuple[str, str]:
        """
        Fetches the git diff using strict token filters.
        Returns: (diff_content, diff_type) where diff_type is 'full' or 'stat'
        """
        # Base command excluding heavy lock/data files
        cmd = ["diff", "--cached", "--"] + self.EXCLUDE_PATTERNS
        success, diff_text = self._run_git(cmd)

        if not success or not diff_text.strip():
            # If standard diff empty, check if untracked files exist
            success, diff_text = self._run_git(["diff", "--cached"])

        # SAFEGUARD: If raw diff is too large, fall back to file stats summary (--stat)
        if len(diff_text) > self.max_diff_chars:
            print(f"[Token Guard] Diff size ({len(diff_text)} chars) exceeds budget limit.")
            print("[Token Guard] Switching to lightweight '--stat' mode to save tokens...")
            
            stat_cmd = ["diff", "--cached", "--stat"]
            _, stat_text = self._run_git(stat_cmd)
            return stat_text, "stat"

        return diff_text, "full"

    def generate_commit_message(self, diff_text: str, diff_type: str) -> str:
        """
        Sends guarded diff to LLM and returns commit message.
        """
        # Layer 1: Local handling for empty diffs
        if not diff_text.strip():
            return "Chore: routine update and minor cleanups"

        # Layer 2: Local handling for first commit (0 tokens consumed)
        if self.is_first_commit():
            return "Initial commit: initialize project structure and baseline files"

        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set.")

        system_prompt = (
            "You are an expert developer assistant. Write a concise, single-line conventional commit message "
            "(e.g., feat:, fix:, refactor:, docs:, chore:) based on the provided git changes. "
            "Return ONLY the commit message string without quotes or conversational text."
        )

        # Layer 3: Hard character truncation guardrail
        safe_payload = diff_text[:self.max_diff_chars]

        user_content = (
            f"Git Changes Summary:\n{safe_payload}" 
            if diff_type == "stat" 
            else f"Git Code Diff:\n{safe_payload}"
        )

        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "max_tokens": 60,  # Limits model output tokens
            "temperature": 0.2
        }

        try:
            response = requests.post(self.groq_url, headers=headers, json=payload, timeout=8)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[Warning] API call failed ({e}). Falling back to local message.")
            return "Chore: automated code update"

    def commit(self, message: str) -> tuple[bool, str]:
        """Executes git commit."""
        return self._run_git(["commit", "-m", message])

    def push(self) -> tuple[bool, str]:
        """Pushes to remote branch."""
        return self._run_git(["push"])

    def auto_commit_and_push(self, custom_message: str = None) -> dict:
        """Main execution function triggered by Jarvis."""
        if not self.is_git_repo():
            return {"status": "error", "message": "Not a valid Git repository."}

        # Step 1: Stage
        add_ok, add_err = self.stage_all()
        if not add_ok:
            return {"status": "error", "message": f"Staging failed: {add_err}"}

        # Step 2: Get Guarded Diff
        diff_text, diff_type = self.get_safe_diff()

        # Step 3: Determine Commit Message
        if custom_message:
            commit_msg = custom_message
        else:
            commit_msg = self.generate_commit_message(diff_text, diff_type)

        # Step 4: Commit
        commit_ok, commit_err = self.commit(commit_msg)
        if not commit_ok:
            return {"status": "info/error", "message": f"Nothing committed or failed: {commit_err}"}

        # Step 5: Push
        push_ok, push_err = self.push()
        if not push_ok:
            return {
                "status": "warning", 
                "message": f"Committed locally as '{commit_msg}', but push failed: {push_err}"
            }

        return {
            "status": "success",
            "commit_message": commit_msg,
            "diff_mode_used": diff_type,
            "message": "Successfully committed and pushed code to GitHub!"
        }
    # Add this method back inside TokenGuardedGitAssistant class:
    def summarize_today_changes(self) -> str:
        """Session Recall feature: Summarizes today's commits."""
        success, logs = self._run_git(["log", "--since=midnight", "--oneline"])
        if not success or not logs.strip():
            return "No commits logged today yet."
        return f"Commits made today:\n{logs}"


# Example Usage inside your Jarvis agent framework:
if __name__ == "__main__":
    # Ensure GROQ_API_KEY is set in environment or passed directly
    # os.environ["GROQ_API_KEY"] = "gsk_..."

    # 1. Fixed class name here
    assistant = TokenGuardedGitAssistant(repo_path="/home/leo/projects/personal/Dummpy")

    # Triggered when you tell Jarvis: "Push my changes to GitHub"
    result = assistant.auto_commit_and_push()
    
    print("Jarvis Execution Output:", json.dumps(result, indent=2))

    # Triggered when you ask Jarvis: "What changed today?"
    summary = assistant.summarize_today_changes()
    print("\nDaily Summary:", summary)

