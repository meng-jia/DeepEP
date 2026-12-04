# EP32 document forward + 778ff64 backward

Forward donor: train-w8a8@f016ea853bc5eebb5139773c6a91383d44454de8,
P1-EP32 document blob 2ee9717f616d06f9464e308762275cf4890add56.
Backward donor: perf/ep32-w8a8-merged@778ff6467f781fdd41e54f76f10ddbf2706c1acf.

Runtime mask20 combines the document's forward MTE/MTE with the backward
donor's UDMA/MTE/UDMA. Forward uses the baseline image (data2, original
scale scheduling); backward uses the donor's tuned image (data3, independent
scale, window16, owner rotation and borrowed FIX scheduling). Build using the
unchanged 778ff64 EP32 mask22 compiled policy. This compiled mask describes
the donor tuned image; it does not overwrite the real runtime mask20.

Only the backward host selector normalizes world32/mask20 to the donor's
mask22 admission check. The actual kernel parameter remains20. Transport
bits0/1 are unused by backward, and bits2/3/4 are identical between20 and22.
The original forward selector rejects20, so its baseline image is intentional.
The forward wave and unpermute headers are restored byte-for-byte from the
document donor. Backward device sources and shared implementation are unchanged
from778ff64; the identity manifest records their hashes. Public APIs, saved
formats, X replay, K/TopK order, clipping and BF16 rounding are unchanged.

The existing 778 full8 forward checkers describe a different configuration;
they are not claims about the document forward. This branch's portable
selector contract verifies the intended asymmetric image choice and negative
shape/mode/transport cases. Device correctness and MFU remain NOT_RUN until
32-rank output hashes, raw kernel traces and native identities are verified.
Keep shared experts, warmup2/loops12, independent Event12, max32-per-call
statistics and864TFLOP/s. Full regression, ABBA, model and training NOT_RUN.
