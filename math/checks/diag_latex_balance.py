import re, sys

path = sys.argv[1] if len(sys.argv) > 1 else "ENERGY_DERIVATION_EN.md"
src = open(path).read()

# ---- 1. block $$...$$ balance ----
blocks = re.findall(r'\$\$(.*?)\$\$', src, re.S)
print(f"num $$ blocks: {len(blocks)}")

bad = 0
for i, b in enumerate(blocks):
    lb = b.count('{') - b.count('\\{')
    rb = b.count('}') - b.count('\\}')
    left = len(re.findall(r'\\left', b))
    right = len(re.findall(r'\\right', b))
    issues = []
    if lb != rb:
        issues.append(f"braces {lb}!={rb}")
    if left != right:
        issues.append(f"left/right {left}!={right}")
    if '\\mathbb{1}' in b or '\\mathbb 1' in b:
        issues.append("mathbb1")
    if '::=' in b:
        issues.append("::=")
    if '\\coloneqq' in b:
        issues.append("coloneqq")
    if '\\lesssim' in b:
        issues.append("lesssim(ams)")
    if re.search(r'\\text\{[^}]*[一-鿿]', b):
        issues.append("CJK-in-text")
    if issues:
        bad += 1
        print(f"  BLOCK {i}: {issues}")
        print("    >> " + b[:140].replace('\n', '\\n'))

print(f"bad blocks: {bad}")

# ---- 2. inline $ parity per line (outside $$ blocks) ----
# crude: mask $$ blocks then count $ per line
masked = src
for m in re.finditer(r'\$\$.*?\$\$', masked, re.S):
    pass
# split lines, remove $$ blocks content, count remaining $
lines = src.split('\n')
print("\n--- inline $ parity (odd count may break GitHub) ---")
for ln, line in enumerate(lines, 1):
    # strip $$...$$ spans
    tmp = re.sub(r'\$\$.*?\$\$', '', line, flags=re.S)
    n = tmp.count('$')
    if n % 2 == 1:
        print(f"  line {ln}: odd $ count={n}: {line[:120]}")
print("done")
