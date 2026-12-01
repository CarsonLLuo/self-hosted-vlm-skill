# self-hosted-vlm skill

A [Claude Code](https://docs.claude.com/en/docs/claude-code) skill that connects to your own GPU server over SSH, checks or deploys a [vLLM](https://docs.vllm.ai) vision-language model (default `Qwen/Qwen3.5-9B`), opens an SSH tunnel, and points your client at it as an OpenAI-compatible endpoint. It was written for [Aria Dev Workspace](https://github.com/CallMeSaltyF1sh/aria-dev-workspace) but works with any OpenAI-compatible client.

> [!IMPORTANT]
> Inference sends frames from your laptop to the server. A rented cloud GPU is a third party: use it **only for pilot or test recordings**. Formal study recordings belong on institutional GPUs such as the KTH compute cluster. The skill asks about this before the first inference.

## What it does

1. Picks a server from your `~/.ssh/config` and checks key-based SSH login.
2. Checks the GPU and whether vLLM is already serving the model with the right settings.
3. Deploys or restarts vLLM if needed, after asking you: loopback only, thinking off by default, room for 60-image requests.
4. Verifies inference on the server: valid JSON, a 60-image request, no reasoning tokens.
5. Opens an SSH tunnel so the model is reachable at `http://127.0.0.1:18000/v1` on your laptop.
6. In Dev Workspace, adds `SELF_HOSTED_API_URL` and `SELF_HOSTED_MODELS` to `.env.local`, restarts the launcher and confirms the model shows as configured.
7. Reports what changed and reminds you to stop cloud instances when idle.

It also includes the pitfalls found during the pilot, such as vast.ai's single-line `/etc/vllm-args.conf` and `supervisorctl restart` leaving the old engine running.

## Requirements

- An NVIDIA GPU server with **at least 24 GB of VRAM**, and vLLM installed (or a vLLM image such as vast.ai's template)
- **Key-based SSH** to the server with an alias in `~/.ssh/config`. The skill never uses passwords.

  ```sshconfig
  Host my-gpu
    HostName <server address>
    Port <ssh port>
    User root
    IdentityFile ~/.ssh/id_ed25519
  ```

  Check with `ssh -o BatchMode=yes my-gpu 'nvidia-smi'`: it must log in without a prompt.
- Claude Code on your laptop

## Install

Personal (all projects):

```bash
git clone https://github.com/CarsonLLuo/self-hosted-vlm-skill ~/.claude/skills/self-hosted-vlm
```

Or for one project only, clone it into that project's `.claude/skills/self-hosted-vlm/`. Restart Claude Code afterwards so it picks up the skill.

## Use

Ask in plain language, for example:

- "Connect to my-gpu and get the VLM running for Dev Workspace."
- "Check if vLLM on my-gpu is still up, and reopen the tunnel."
- "Restart vLLM on my-gpu with thinking off."

You can also invoke it directly with `/self-hosted-vlm`.

## Privacy and secrets

- The skill refers to servers only by their SSH alias. It does not write IP addresses, ports, user names or keys into any repository, and it masks API keys when reading `.env.local`.
- vLLM is always bound to `127.0.0.1` on the server. It is reachable only through SSH and needs no API key.
- Keep your own `~/.ssh/config` and `.env.local` out of version control.

## Files

- [`SKILL.md`](SKILL.md): the instructions Claude Code follows.
