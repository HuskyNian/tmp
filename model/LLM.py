import os
import math
import requests
from openai import AzureOpenAI,OpenAI
import time
#from azure.identity import AzureCliCredential, ChainedTokenCredential, DefaultAzureCredential, get_bearer_token_provider
def AzureCliCredential():
    pass
def ChainedTokenCredential():
    pass
def DefaultAzureCredential():
    pass
def get_bearer_token_provider():
    pass
# import google.generativeai as genai

DEFAULT_PROXY_BASE_URL = "http://35.220.164.252:3888/v1/chat/completions"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"


def _estimate_tokens(text):
    if not text:
        return 0
    return int(math.ceil(len(text) / 4.0))


def _config_get(config, key, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        value = config
        for part in key.split('.'):
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return default
        return value
    if hasattr(config, "get"):
        try:
            return config.get(key, default=default)
        except TypeError:
            return config.get(key, default)
    return default


class LLM:
    def __init__(self,model='chatgpt',config=None):
        
        print(f'using model: {model}')
        self.model_choice = model
        self.config = config
        self.t = _config_get(self.config, 'model.temperature', default=None)
        self.proxy_provider = None
        if ',' in model:
            self.proxy_provider, self.model_choice = model.split(',', 1)
            self.proxy_provider = self.proxy_provider.strip().lower()
            self.model_choice = self.model_choice.strip()
            self.chat = self.proxy_chat
        else:
            self.model = self._init_model(model)
            self.chat = self._init_chat(model)
        print('model choice:',self.model_choice)
        self.input_tokens = 0
        self.output_tokens = 0

    def proxy_chat(self,content):
        use_openrouter = self.proxy_provider in {"openrouter", "or"}
        base_url = (
            _config_get(self.config, "model.openrouter_base_url", default=OPENROUTER_BASE_URL)
            if use_openrouter
            else _config_get(self.config, "model.proxy_base_url", default=DEFAULT_PROXY_BASE_URL)
        )
        api_key = os.getenv("MY_API_KEY")
        if not api_key:
            env_name = "OPENROUTER_API_KEY or MY_API_KEY" if use_openrouter else "MY_API_KEY"
            raise ValueError(f"Missing API key. Please set {env_name}.")
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"  
        }
        
        if self.t is not None:
            data = {
                "model": self.model_choice, # 可以替换为需要的模型
                "messages": [
                    {"role": "user", "content": content}
                ],
                
                "temperature": self.t # 自行修改温度等参数
            }
        else:
            data = {
                "model": self.model_choice, # 可以替换为需要的模型
                "messages": [
                    {"role": "user", "content": content}
                ],
                
            }
        if use_openrouter:
            # OpenRouter reasoning.effort options:
            # - "none": disable reasoning entirely; some endpoints reject this because reasoning is mandatory.
            # - "minimal": lowest enabled reasoning effort, about 10% of max tokens.
            # - "low": light reasoning, about 20% of max tokens.
            # - "medium": balanced reasoning, about 50% of max tokens.
            # - "high": deep reasoning, about 80% of max tokens.
            # - "xhigh": maximum reasoning, about 95% of max tokens; Google models map this down to "high".
            # For Gemini/OpenRouter, use "minimal" as the lowest safe option instead of "none".
            reasoning_effort = _config_get(self.config, "model.reasoning_effort", default="minimal")
            data["reasoning"] = {"effort": reasoning_effort}
            site_url = _config_get(self.config, "model.openrouter_site_url", default=None)
            app_name = _config_get(self.config, "model.openrouter_app_name", default=None)
            if site_url:
                headers["HTTP-Referer"] = site_url
            if app_name:
                headers["X-Title"] = app_name
        while True:
            try:
                response = requests.post(
                    base_url,
                    headers=headers,
                    json=data,
                    timeout=_config_get(self.config, "model.timeout", default=300),
                )
                if response.status_code != 200:
                    print(f"Request failed with status code {response.status_code}")
                    try:
                        print("Response JSON:", response.json())
                    except Exception:
                        print("Response text:", response.text)
                    response.raise_for_status()
                else:
                    break
            except requests.exceptions.HTTPError:
                raise
            except Exception as e:
                print(f'Exception {e},retry in 20s')
                time.sleep(5)
        response = response.json()
        output = response['choices'][0]['message']['content']
        usage = response.get('usage', {})
        self.input_tokens += int(usage.get('prompt_tokens', _estimate_tokens(content)))
        self.output_tokens += int(usage.get('completion_tokens', _estimate_tokens(output)))
        
        return output

    def _init_chat(self,model):
        if model == 'chatgpt':
            return self.gpt_chat
        elif model == 'llama':
            return self.llama_chat
        elif model == 'gemini':
            return self.gemini_chat
        elif model == 'deepseek':
            return self.deepseek_chat

    def _init_model(self,model):
        if model == 'chatgpt':
            return self._init_chatgpt()
        elif model == 'llama':
            return self._init_llama()
        elif model == 'gemini':
            return self._init_gemini()
        elif model == 'deepseek':
            return self._init_deepseek()

    def _init_deepseek(self):
        client = OpenAI(api_key="", base_url="https://api.deepseek.com")
        return client
    
    def deepseek_chat(self,content):
        response = self.model.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a helpful chemist and biologist"},
                {"role": "user", "content": content},
            ],
            stream=False
        )
        return response.choices[0].message.content
    
    def _init_gemini(self):
        genai.configure(api_key="")
        model = genai.GenerativeModel("gemini-1.5-flash")
        return model
    
    def gemini_chat(self,content):
        response = self.model.generate_content(content)
        print(response.text)
        return response.text

    def _init_llama(self):
        client = OpenAI(
            base_url="http://localhost:8000/v1",
            api_key="token-abc123",
        )
        return client
    
    def llama_chat(self,content):
        completion = self.model.chat.completions.create(
            model="NousResearch/Meta-Llama-3-8B-Instruct",
            messages=[
                {"role": "user", "content": content}
            ]
        )
        return completion.choices[0].message.content
        


    def _init_chatgpt(self):
        # Set the necessary variables
        resource_name = "ds-chatgpt4o-ai-swedencentral"#"gcrgpt4aoai2c" sfm-openai-sweden-central  ds-chatgpt4o-ai-swedencentral
        endpoint = f"https://{resource_name}.openai.azure.com/"
        api_version = "2024-02-15-preview"  # Replace with the appropriate API version

        azure_credential = ChainedTokenCredential(
            AzureCliCredential(),
            DefaultAzureCredential(
                exclude_cli_credential=True,
                # Exclude other credentials we are not interested in.
                exclude_environment_credential=True,
                exclude_shared_token_cache_credential=True,
                exclude_developer_cli_credential=True,
                exclude_powershell_credential=True,
                exclude_interactive_browser_credential=True,
                exclude_visual_studio_code_credentials=True,
                managed_identity_client_id=os.environ.get("DEFAULT_IDENTITY_CLIENT_ID"),
            )
        )

        token_provider = get_bearer_token_provider(azure_credential,
            "https://cognitiveservices.azure.com/.default")
        client = AzureOpenAI(
            api_version=api_version,
            azure_endpoint=endpoint,
            azure_ad_token_provider=token_provider
        )
        
        
        return client
    
    def gpt_chat(self, content):
        completion = self.model.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a helpful assistant who can propose novel and powerful molecules based on your domain knowledge."},
                {
                    "role": "user",
                    "content": content,
                },
            ],
        )
        res = completion.choices[0].message.content
        return res