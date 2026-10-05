import subprocess

def run_in_sandbox(command: str, timeout: int | None = None) -> str:
    """
    Executes a shell command as the restricted user `Ki0n`.
    Returns the combined stdout and stderr.
    """
    # Wrap the command with sudo to execute as Ki0n with Ki0n's home directory (-H)
    # Note: requires passwordless sudo for Ki0n configured in sudoers
    full_command = ["sudo", "-n", "-u", "Ki0n", "-H", "--", "bash", "-c", command]
    
    timeout = timeout or 30
    try:
        result = subprocess.run(
            full_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout
        )
        return result.stdout
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout} seconds."
    except Exception as e:
        return f"Error executing command: {str(e)}"
