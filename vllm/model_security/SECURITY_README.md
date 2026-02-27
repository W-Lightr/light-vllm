# vLLM Model Security

为 vLLM 提供模型加密保护、授权校验功能，支持 safetensors 和 GGUF 格式。

## 功能特性

- **AES-256-GCM 加密**：流式加密，支持任意大小模型
- **离线授权验证**：RSA-2048 签名，无需联网
- **机器指纹绑定**：支持单机、集群、不绑定三种策略
- **透明集成**：自动检测加密模型，vLLM 其余代码零修改

## 文件结构

```
vllm/model_security/
├── __init__.py
├── crypto.py              # AES-256-GCM 加解密核心
├── fingerprint.py         # 机器指纹生成
├── license.py             # 授权管理和验证
├── encrypted_loader.py    # vLLM 集成层
└── cli/
    ├── __init__.py
    ├── encrypt_model.py   # 模型加密工具
    ├── gen_license.py     # 授权生成工具
    └── get_fingerprint.py # 机器指纹获取工具
```

## 依赖安装

```bash
pip install cryptography psutil
```

---

## 完整使用流程

### 第一步：生成厂商密钥对（一次性）

```bash
python -m vllm.model_security.cli.gen_license --gen-keypair \
    --private-key vendor_private.pem \
    --public-key  vendor_public.pem
```

> ⚠️ `vendor_private.pem` 必须保密，绝不能分发给客户。
> `vendor_public.pem` 需随加密模型一起分发给客户。

---

### 第二步：加密模型

**加密 HuggingFace safetensors 格式模型目录：**

```bash
python -m vllm.model_security.cli.encrypt_model \
    --input  ./llama-7b \
    --output ./llama-7b-encrypted
```

**加密单个 GGUF 文件：**

```bash
python -m vllm.model_security.cli.encrypt_model \
    --input  ./llama-7b-Q4_K_M.gguf \
    --output ./llama-7b-Q4_K_M.gguf.enc
```

加密后目录结构：
```
llama-7b-encrypted/
├── config.json                               # 原样复制（vLLM 启动需要）
├── tokenizer.json                            # 原样复制
├── model-00001-of-00002.safetensors.enc      # 已加密权重
├── model-00002-of-00002.safetensors.enc      # 已加密权重
└── .model_key                                # DEK 存储文件（权限 600）
```

---

### 第三步：获取客户机器指纹（客户在部署机器上运行）

```bash
python -m vllm.model_security.cli.get_fingerprint
# 输出：a1b2c3d4e5f6...（发送给厂商）

# 查看详细组成：
python -m vllm.model_security.cli.get_fingerprint --verbose
```

---

### 第四步：生成授权文件（厂商操作）

**不绑定机器（测试用）：**

```bash
python -m vllm.model_security.cli.gen_license \
    --model-dir ./llama-7b-encrypted \
    --vendor-key vendor_private.pem \
    --customer   "测试客户" \
    --policy     none \
    --out        test.lic
```

**绑定单台机器（推荐生产用）：**

```bash
python -m vllm.model_security.cli.gen_license \
    --model-dir  ./llama-7b-encrypted \
    --vendor-key vendor_private.pem \
    --customer   "Acme Corp" \
    --fingerprint a1b2c3d4e5f6... \
    --policy     single \
    --expire     2027-12-31 \
    --out        acme_corp.lic
```

**绑定集群（多节点分布式）：**

```bash
python -m vllm.model_security.cli.gen_license \
    --model-dir   ./llama-7b-encrypted \
    --vendor-key  vendor_private.pem \
    --customer    "BigCorp" \
    --fingerprint "fp_node0,fp_node1,fp_node2" \
    --policy      cluster \
    --max-nodes   3 \
    --expire      2027-12-31 \
    --out         bigcorp.lic
```

---

### 第五步：交付给客户

交付内容：
```
llama-7b-encrypted/     ← 加密模型目录
acme_corp.lic           ← 授权文件
vendor_public.pem       ← 厂商公钥（用于验证授权签名）
```

---

### 第六步：客户运行模型

**方式一：将授权文件和公钥放入模型目录（自动发现）：**

```bash
cp acme_corp.lic     ./llama-7b-encrypted/model.lic
cp vendor_public.pem ./llama-7b-encrypted/vendor_public.pem

python -m vllm.entrypoints.openai.api_server \
    --model ./llama-7b-encrypted \
    --port 8000
```

**方式二：显式指定路径：**

```bash
python -m vllm.entrypoints.openai.api_server \
    --model ./llama-7b-encrypted \
    --model-loader-extra-config '{"license_path": "./acme_corp.lic", "vendor_pubkey_path": "./vendor_public.pem"}' \
    --port 8000
```

---

## 技术说明

### 加密文件格式

```
┌─────────────────────────────────────────────────────┐
│  Header (32 bytes)                                  │
│    magic:      "VLLMENC\x00"  (8 bytes)             │
│    version:    1              (1 byte)              │
│    algorithm:  1 (AES-256-GCM)(1 byte)              │
│    key_id:     UUID           (16 bytes)            │
│    reserved:                  (6 bytes)             │
├─────────────────────────────────────────────────────┤
│  Chunk 0: size(4B) | nonce(12B) | ciphertext+tag    │
│  Chunk 1: size(4B) | nonce(12B) | ciphertext+tag    │
│  ...（每块 64MB，独立 nonce，防止重放攻击）           │
└─────────────────────────────────────────────────────┘
```

### 大模型内存说明

解密使用 generator 流式处理，每次只有一个 shard 在解密缓冲区：

| 模型大小 | 解密峰值内存 | 可行性 |
|---------|------------|--------|
| 7B (14GB) | ~shard大小(2-5GB) | ✅ |
| 70B (140GB) | ~shard大小(2-5GB) | ✅ |
| 671B (1.3TB) | ~shard大小(2-5GB) | ✅ |

tensor 加载到 GPU 后，CPU 侧解密内存立即释放。

### 分布式部署

- **单机多卡 (TP/PP)**：使用 `single` 策略，绑定该机器指纹
- **多机多卡**：使用 `cluster` 策略，列出所有节点指纹
- **容器/云环境**：使用 `none` 策略，依靠网络隔离和容器安全

### vLLM 代码改动范围

仅修改 `vllm/model_executor/model_loader/loader.py` 的 `get_model_loader()` 函数，
添加约 8 行自动检测逻辑。其余 vLLM 代码**零修改**。

升级 vLLM 版本时，只需关注此处是否有 merge 冲突。

---

## 安全注意事项

1. `vendor_private.pem` 必须严格保密，建议存入 HSM 或加密保险库
2. `.model_key` 文件权限为 `600`（仅所有者可读）
3. 授权文件 `.lic` 包含 RSA 签名，无法伪造
4. 运行时 DEK 仅驻留内存，进程退出即消失，不写磁盘
5. 每个加密 chunk 使用独立随机 nonce，防止重放攻击
