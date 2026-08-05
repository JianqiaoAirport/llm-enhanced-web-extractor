import os
import math
import time
import requests
import json
import re

from openai import OpenAI
from tqdm import tqdm


def get_token_moonshot(messages, api_key, model="moonshot-v1-8k", api_url="https://api.moonshot.cn/v1/tokenizers/estimate-token-count"):
    payload = {"model": model,
              "messages": messages}
    headers = {'Content-Type': 'application/json',
               'Authorization': f'Bearer {api_key}'
              }
    response = requests.post(api_url, headers=headers, data=json.dumps(payload))
    
    if response.status_code == 200:
        response_data = response.json()
        total_tokens = response_data.get('data', {}).get('total_tokens', None)
        if total_tokens is not None:
            print(f"Total tokens: {total_tokens}")
            return int(total_tokens)
        else:
            print("Error: Unable to retrieve token count.")
            return -1
    else:
        print(f"Failed to get token count. Status code: {response.status_code}")
        return -1

    
def get_token_glm(messages, api_key, model="glm-4-long", api_url="https://open.bigmodel.cn/api/paas/v4/tokenizer"):
    payload = {"model": model,
              "messages": messages}
    headers = {'Content-Type': 'application/json',
               'Authorization': f'Bearer {api_key}'
              }
    response = requests.post(api_url, headers=headers, data=json.dumps(payload))
    
    if response.status_code == 200:
        response_data = response.json()
        total_tokens = response_data.get('usage', {}).get('prompt_tokens', None)
        if total_tokens is not None:
            print(f"Total tokens: {total_tokens}")
            return int(total_tokens)
        else:
            print("Error: Unable to retrieve token count.")
            return -1
    else:
        print(f"Failed to get token count. Status code: {response.status_code}")
        return -1


def get_num_tokens(messages, api_key, model="glm-4", api_url="https://open.bigmodel.cn/api/paas/v4/tokenizer"):
    if model.startswith('glm'):
        return get_token_glm(messages, api_key, model=model, api_url=api_url)
    elif model.startswith('moonshot'):
        return get_token_moonshot('moonshot')
    else:
        print("Unsupported model counter!")
        return -1
    
def get_response(messages, api_key, base_url='https://open.bigmodel.cn/api/paas/v4', model="glm-4.7", temperature=0.01, top_p=0.1, max_tokens=65536, response_format="text"):  
    """
    temperature: (0.01, 1.0)
    top_p: (0.0, 1.0)
    max_tokens: [1, 65536]
    """
    client = OpenAI(api_key=api_key, base_url=base_url) 
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=65536,
        stream=False,
        extra_body={
            "thinking": {
                "type": "disabled",
            },
        }
    )
    
    return response.choices[0].message.content



def message_construction_from_prompt(messages, prompt):
    message = {"role": "user", "content": prompt}
    messages.append(message)
    return messages

def messages_construction_from_response(messages, response):
    message = {"role": "assistant", "content": response}
    messages.append(message)
    return messages

def chat(prompt, messages, api_key, base_url='https://open.bigmodel.cn/api/paas/v4', model="glm-4.7", temperature=0.01, top_p=0.1, max_tokens=8192, response_format="text"):
    messages = message_construction_from_prompt(messages, prompt)
    response = get_response(messages, api_key, base_url, model=model, temperature=temperature, top_p=top_p, max_tokens=max_tokens, response_format=response_format)
    messages = messages_construction_from_response(messages, response)
    return response, messages