```
pip install -e "python" --no-build-isolation
```
```
'/root/.cache/modelscope/hub/models/Qwen/Qwen3-8B'

python -m sglang.launch_server \
  --model-path /root/.cache/modelscope/hub/models/Qwen/Qwen3-8B \
  --tp-size 1 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 30000
```