# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from llamafactory.train.tuner import run_exp  # use absolute import


def launch():
    run_exp()

# import argparse
# import yaml  # 如果你用的是 ruamel.yaml 也可以换成它
# from llamafactory.train.tuner import run_exp


# def launch():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--config", type=str, required=True)
#     parser.add_argument("--pre_import_module", type=str, default=None)
#     args = parser.parse_args()

#     if args.pre_import_module:
#         __import__(args.pre_import_module)

#     # ✅ 手动加载 config.yaml 为 Python 字典
#     with open(args.config, "r") as f:
#         config = yaml.safe_load(f)

#     # ✅ config 要是 dict，包含 "args" 字段
#     run_exp(config)

# def launch():
#     import argparse
#     import yaml
#     from llamafactory.train.tuner import run_exp

#     parser = argparse.ArgumentParser()
#     parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
#     parser.add_argument("--pre_import_module", type=str, default=None, help="Optional module to import before training.")
#     args, unknown_args = parser.parse_known_args()

#     # ✅ Optional: patch or initialize external modules before training
#     if args.pre_import_module:
#         __import__(args.pre_import_module)

#     if args.config is not None:
#         try:
#             with open(args.config, "r") as f:
#                 config = yaml.safe_load(f)
#             assert isinstance(config, dict) and "args" in config, "YAML must contain 'args' field."
#             run_exp(config)
#         except Exception as e:
#             print(f"❌ Failed to load config from {args.config}: {e}")
#             exit(1)
#     else:
#         # fallback: directly run with internal/default args (e.g. from Python config)
#         print("⚠️ No config file provided. Falling back to default behavior.")
#         run_exp()


if __name__ == "__main__":
    launch()
