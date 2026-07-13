import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from openai import OpenAI


API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1",
)


def read_file(file_path: str) -> str:
    """Read and return the contents of a file."""
    path = Path(file_path).expanduser().resolve()

    if not path.exists():
        return f"Error: File does not exist: {path}"

    if not path.is_file():
        return f"Error: Path is not a file: {path}"

    try:
        return path.read_text(encoding="utf-8")
    except PermissionError:
        return f"Error: Permission denied: {path}"
    except UnicodeDecodeError:
        return f"Error: File is not valid UTF-8 text: {path}"
    except OSError as error:
        return f"Error reading file: {error}"


def write_file(file_path: str, content: str) -> str:
    """Write content to a file."""
    path = Path(file_path).expanduser().resolve()

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Successfully wrote content to: {path}"
    except PermissionError:
        return f"Error: Permission denied: {path}"
    except OSError as error:
        return f"Error writing file: {error}"


def run_bash(command: str) -> str:
    """Execute a shell command and return its output."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 60 seconds."
    except OSError as error:
        return f"Error executing command: {error}"

    output = [f"Exit code: {result.returncode}"]

    if result.stdout:
        output.append(f"STDOUT:\n{result.stdout.strip()}")

    if result.stderr:
        output.append(f"STDERR:\n{result.stderr.strip()}")

    if not result.stdout and not result.stderr:
        output.append("Command completed with no output.")

    return "\n\n".join(output)


def execute_tool(function_name: str, arguments: dict) -> str:
    """Execute a tool requested by the model."""
    if function_name == "Read":
        file_path = arguments.get("file_path")

        if not file_path:
            return "Error: file_path is required."

        return read_file(file_path)

    if function_name == "Write":
        file_path = arguments.get("file_path")
        content = arguments.get("content")

        if not file_path:
            return "Error: file_path is required."

        if content is None:
            return "Error: content is required."

        return write_file(file_path, content)

    if function_name == "Bash":
        command = arguments.get("command")

        if not command:
            return "Error: command is required."

        return run_bash(command)

    return f"Error: Unknown tool: {function_name}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Claude through OpenRouter with file and shell tools."
    )
    parser.add_argument(
        "-p",
        "--prompt",
        required=True,
        help="Prompt to send to the model.",
    )
    args = parser.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
    )

    messages = [
        {
            "role": "user",
            "content": args.prompt,
        }
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path to the file to read.",
                        }
                    },
                    "required": ["file_path"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path to the file to write.",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to write to the file.",
                        },
                    },
                    "required": ["file_path", "content"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The shell command to execute.",
                        }
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
            },
        },
    ]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools,
        )

        if not chat.choices:
            raise RuntimeError("No choices in response")

        message = chat.choices[0].message

        assistant_message = {
            "role": "assistant",
            "content": message.content,
        }

        if message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in message.tool_calls
            ]

        messages.append(assistant_message)

        if not message.tool_calls:
            print(message.content or "")
            break

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name

            print(
                f"Executing tool: {function_name}",
                file=sys.stderr,
            )

            try:
                function_arguments = json.loads(
                    tool_call.function.arguments
                )

                if not isinstance(function_arguments, dict):
                    tool_result = (
                        "Error: Tool arguments must be a JSON object."
                    )
                else:
                    tool_result = execute_tool(
                        function_name,
                        function_arguments,
                    )

            except json.JSONDecodeError as error:
                tool_result = f"Error: Invalid tool arguments: {error}"
            except Exception as error:
                tool_result = (
                    f"Error while executing {function_name}: {error}"
                )

            print(tool_result, file=sys.stderr)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )


if __name__ == "__main__":
    main()