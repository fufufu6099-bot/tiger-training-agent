"""Keep DeepSeek's reasoning context across non-streaming tool calls."""

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI


class DeepSeekChatModel(ChatOpenAI):
    """Adapt Chat Completions so LangChain can replay DeepSeek's extra field."""

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump(warnings=False)
        for generation, choice in zip(result.generations, data["choices"], strict=True):
            reasoning = choice["message"].get("reasoning_content")
            if isinstance(generation.message, AIMessage) and isinstance(reasoning, str):
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if payload.get("tools"):
            messages = self._convert_input(input_).to_messages()
            for original, serialized in zip(messages, payload["messages"], strict=True):
                if isinstance(original, AIMessage):
                    reasoning = original.additional_kwargs.get("reasoning_content")
                    if isinstance(reasoning, str):
                        serialized["reasoning_content"] = reasoning
        return payload
