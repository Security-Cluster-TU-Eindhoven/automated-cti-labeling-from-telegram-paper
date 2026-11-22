import json
import re
import time
import hashlib
import os
import requests
from jsonschema import validate, ValidationError

# =============================================================================
# === UTILITIES ===
# =============================================================================
def parse_json_response(content):
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        return json.loads(match.group(0)) if match else {}

def validate_output(parsed_json, schema):
    try:
        validate(instance=parsed_json, schema=schema)
        return True, None
    except ValidationError as e:
        return False, str(e)

# =============================================================================
# === LM STUDIO PROVIDER ===
# =============================================================================
class LMStudioProvider:
    def __init__(self, client, model_name):
        self.client = client
        self.model_name = model_name

    def generate(self, system_text, user_text, schema):
        try:
            res = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": user_text},
                ],
                temperature=0.16,
                seed=843,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "cybercrime_classification",
                        "schema": schema,
                        "strict": True
                    },
                }
            )
            content = res.choices[0].message.content.strip()
            return parse_json_response(content), res.usage.completion_tokens, "LM_Studio", None
        except Exception as e:
            return {}, 0, "Failed", str(e)


class LMStudioManager:
    """Dedicated hardware manager for LM Studio (v1 REST API)."""
    def __init__(self, base_url, model_name):
        self.api_url = base_url.replace("/v1", "/api/v1")
        self.model_name = model_name

    def unload_model(self):
        print(f"[*] Attempting to UNLOAD model: {self.model_name}...")
        try:
            # FIX: LM Studio v1 API ONLY accepts 'instance_id' for unloading
            payload = {"instance_id": self.model_name}
            res = requests.post(f"{self.api_url}/models/unload", json=payload, timeout=10)
            
            if res.status_code == 200:
                print(f"  [+] SUCCESS: Unloaded '{self.model_name}'.")
            elif res.status_code == 404:
                # 404 usually means it's already unloaded, which is fine
                print(f"  [-] Model already unloaded or not found.")
            else:
                print(f"  [-] FAILED: Server returned {res.status_code}. Response: {res.text}")
        except Exception as e:
            print(f"  [!] EXCEPTION during unload: {str(e)}")

    def load_model(self, context_length):
        print(f"[*] Attempting to LOAD model: {self.model_name} with {context_length} context...")
        try:
            # FIX: Removed the unsupported 'identifier' key
            payload = {
                "model": self.model_name, 
                "context_length": context_length
            }
            res = requests.post(f"{self.api_url}/models/load", json=payload, timeout=60)
            
            if res.status_code == 200:
                print(f"  [+] SUCCESS: Loaded '{self.model_name}'.")
            else:
                print(f"  [-] FAILED: Server returned {res.status_code}. Response: {res.text}")
        except Exception as e:
            print(f"  [!] EXCEPTION during load: {str(e)}")

    def reload_with_context(self, context_length):
        self.unload_model()
        time.sleep(3) 
        self.load_model(context_length)

# =============================================================================
# === ORCHESTRATOR ===
# =============================================================================
class LLMHelper:
    # Update 1: Add client_cluster and cluster_model to the init arguments
    def __init__(self, mode, client_lms, lms_model, output_dir="THESIS_OUTPUT"):
        self.mode = mode
        self.output_dir = output_dir
        
        # Instantiate the isolated providers
        self.lms_provider = LMStudioProvider(client_lms, lms_model)

    def execute(self, system_text, user_text, schema):
        # Phase 1: Generate Response
        parsed_1, tokens_1, prov_1, err_1 = self.lms_provider.generate(system_text, user_text, schema)

        # Stop instantly if LM Studio fails or returns nothing
        if err_1 or not parsed_1:
            error_reason = err_1 if err_1 else "Model returned empty or unparseable output."
            print(f"\n[CRITICAL ERROR] LM Studio Unavailable or Failed: {error_reason}")
            print("[CRITICAL ERROR] Skipping message.")
            raise ValueError(f"LM Studio Unavailable or Failed: {error_reason}") 

        # Validate the output against the schema just to be safe
        is_valid, validation_err = validate_output(parsed_1, schema)
        if not is_valid:
            raise ValueError(f"Validation Failed: {validation_err}")

        # Return the successful response
        return parsed_1, tokens_1, prov_1
