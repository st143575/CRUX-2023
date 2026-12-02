# README

This directory (CRUX-2023/deploy/vllm/) is a separate uv project (including a virtualenv) for deploying vLLM on a Fedora server.

It contains a `pyproject.toml` and a `uv.lock` file for this separate project.

To rebuild this virtualenv, run `uv sync --project deploy/vllm --locked` in the root directory (i.e. CRUX-2023/).
