#!/bin/sh
# wheel 版本提取件（红线 2 单源）：Makefile WHL_VERSION 经此读取，
# 事实单源 = pyproject.toml 的 version 字段。用法：_whl_version.sh [pyproject 路径]
sed -n 's/^version = "\(.*\)"/\1/p' "${1:-pyproject.toml}"
