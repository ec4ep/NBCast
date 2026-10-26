# Vendored STLDM (github.com/sqfoo/stldm_official, commit 49b2348, MIT). The upstream __init__ (kept as
# __init__.upstream.py.txt) imports stldm.inference -> stldm.stldm_hf -> huggingface_hub, which is only needed to
# download the authors' HKO-7 weights; we train on Nha Be, so the package root imports nothing.
