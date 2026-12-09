# Security

## Model files

A PyTorch `.pt` file is a pickle, and loading an untrusted pickle can run code. This
repository loads checkpoints with `torch.load(weights_only=True)`, which accepts only tensors,
containers and numbers. The release models are safetensors files, which cannot carry code.
Still, load only files you trust, and check the release files against `SHA256SUMS.txt`.

`--warm_parent_sha256` makes the trainer check a parent checkpoint's SHA-256 before it reads
the file.

## Cloud copies

With `--s3_uri`, the trainer runs the `aws` command, which uses your usual AWS credentials.
The trainer never reads, prints or stores them. Use a bucket and a role that can write only
the prefix you give.

## Reporting a vulnerability

Please do not put exploit details in a public issue. Open an issue titled "Security contact"
with no details, and the maintainer will reply with a private channel. Then send the version
or commit, what you observed, and how to reproduce it.
