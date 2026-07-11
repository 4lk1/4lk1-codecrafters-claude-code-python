import argparse
import json
import os
import sys
from pathlib import Path

from openai import OpenAI


API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1",
)


def read_file(file_path: str) -> str:
    """Read and return the contents of a text file."""
    path = Path(file_path).expanduser().resolve()

    if not path.exists():
        return f"Error: File does not exist: {path}"

    if not path.is_file():
        return f"Error: Path is not a file: {path}"

    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: File is not valid UTF-8 text: {path}"
    except PermissionError:
        return f"Error: Permission denied: {path}"
    except OSError as error:
        return f"Error reading file: {error}"


def execute_tool(function_name: str, arguments: dict) -> str:
    """Execute a tool requested by the model."""
    if function_name == "Read":
        file_path = arguments.get("file_path")

        if not file_path:
            return "Error: The file_path argument is required."

        return read_file(file_path)

    return f"Error: Unknown tool: {function_name}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send a prompt to Claude through OpenRouter."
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
                "description": "Read and return the contents of a text file.",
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
        }
    ]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools,
        )

        if not chat.choices:
            raise RuntimeError("No choices were returned by the model")

        message = chat.choices[0].message

        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": tool_call.type,
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in message.tool_calls or []
                ],
            }
        )

        if not message.tool_calls:
            print(message.content or "")
            break

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name

            try:
                function_arguments = json.loads(
                    tool_call.function.arguments
                )
            except json.JSONDecodeError as error:
                tool_result = f"Error: Invalid tool arguments: {error}"
            else:
                print(
                    f"Executing tool: {function_name}",
                    file=sys.stderr,
                )

                tool_result = execute_tool(
                    function_name,
                    function_arguments,
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )


if __name__ == "__main__":
    main()