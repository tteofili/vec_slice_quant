# v4 report: matched-memory slicing vs bit-width

delta = metric(2b-bit @ 50% dims) - metric(b-bit @ 100% dims), mean over b in {1,2}; negative = slicing hurts. 95% CI = query bootstrap (dataset-equal-weight for aggregates).


## Slicing method: random

| class | model | quantizer | metric | datasets | delta | 95% CI |
|---|---|---|---|---|---|---|
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.177 | [-0.184, -0.170] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.037 | [-0.045, -0.030] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.099 | [+0.093, +0.105] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.025 | [-0.033, -0.018] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.004 | [-0.005, +0.013] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.168 | [+0.161, +0.175] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.010 | [-0.018, -0.003] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.003 | [-0.005, +0.012] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.174 | [+0.167, +0.181] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.005 | [-0.012, +0.002] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.001 | [-0.010, +0.008] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.134 | [+0.127, +0.142] |
| B: MRL-trained | nomic | OSQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.088 | [-0.094, -0.083] |
| B: MRL-trained | nomic | OSQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.011 | [-0.016, -0.006] |
| B: MRL-trained | nomic | OSQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.054 | [+0.050, +0.059] |
| B: MRL-trained | nomic | RotSQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.036 | [-0.042, -0.030] |
| B: MRL-trained | nomic | RotSQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.001 | [-0.007, +0.005] |
| B: MRL-trained | nomic | RotSQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.084 | [+0.079, +0.090] |
| B: MRL-trained | nomic | RaBitQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.055 | [-0.061, -0.049] |
| B: MRL-trained | nomic | RaBitQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.003 | [-0.008, +0.003] |
| B: MRL-trained | nomic | RaBitQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.064 | [+0.059, +0.070] |
| B: MRL-trained | nomic | SQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.039 | [-0.045, -0.034] |
| B: MRL-trained | nomic | SQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.009 | [-0.015, -0.004] |
| B: MRL-trained | nomic | SQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.063 | [+0.058, +0.069] |
| B: MRL-trained | jina | OSQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.073 | [-0.078, -0.068] |
| B: MRL-trained | jina | OSQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.009 | [-0.014, -0.005] |
| B: MRL-trained | jina | OSQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.024 | [+0.020, +0.029] |
| B: MRL-trained | jina | RotSQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.045 | [-0.050, -0.040] |
| B: MRL-trained | jina | RotSQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.005 | [-0.011, +0.000] |
| B: MRL-trained | jina | RotSQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.068 | [+0.063, +0.073] |
| B: MRL-trained | jina | RaBitQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.059 | [-0.064, -0.054] |
| B: MRL-trained | jina | RaBitQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.007 | [-0.013, -0.002] |
| B: MRL-trained | jina | RaBitQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.054 | [+0.049, +0.058] |
| B: MRL-trained | jina | SQ | recall | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.030 | [-0.035, -0.025] |
| B: MRL-trained | jina | SQ | ndcg | arguana,fiqa,nfcorpus,quora100k,scidocs | -0.006 | [-0.012, +0.000] |
| B: MRL-trained | jina | SQ | recall_slice | arguana,fiqa,nfcorpus,quora100k,scidocs | +0.055 | [+0.050, +0.061] |
| C: general non-MRL, low rank | gte | OSQ | recall | dbpedia100k,fiqa,quora100k | -0.095 | [-0.102, -0.088] |
| C: general non-MRL, low rank | gte | OSQ | ndcg | fiqa,quora100k | -0.011 | [-0.018, -0.004] |
| C: general non-MRL, low rank | gte | OSQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.054 | [+0.048, +0.060] |
| C: general non-MRL, low rank | gte | RotSQ | recall | dbpedia100k,fiqa,quora100k | -0.081 | [-0.089, -0.074] |
| C: general non-MRL, low rank | gte | RotSQ | ndcg | fiqa,quora100k | +0.001 | [-0.007, +0.009] |
| C: general non-MRL, low rank | gte | RotSQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.069 | [+0.063, +0.076] |
| C: general non-MRL, low rank | gte | RaBitQ | recall | dbpedia100k,fiqa,quora100k | -0.086 | [-0.093, -0.077] |
| C: general non-MRL, low rank | gte | RaBitQ | ndcg | fiqa,quora100k | -0.006 | [-0.014, +0.003] |
| C: general non-MRL, low rank | gte | RaBitQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.062 | [+0.056, +0.069] |
| C: general non-MRL, low rank | gte | SQ | recall | dbpedia100k,fiqa,quora100k | -0.074 | [-0.083, -0.066] |
| C: general non-MRL, low rank | gte | SQ | ndcg | fiqa,quora100k | -0.014 | [-0.023, -0.004] |
| C: general non-MRL, low rank | gte | SQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.029 | [+0.021, +0.037] |
| C: general non-MRL, low rank | arctic | OSQ | recall | dbpedia100k,fiqa,quora100k | -0.104 | [-0.112, -0.095] |
| C: general non-MRL, low rank | arctic | OSQ | ndcg | fiqa,quora100k | -0.016 | [-0.028, -0.005] |
| C: general non-MRL, low rank | arctic | OSQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.097 | [+0.090, +0.105] |
| C: general non-MRL, low rank | arctic | RotSQ | recall | dbpedia100k,fiqa,quora100k | -0.032 | [-0.041, -0.024] |
| C: general non-MRL, low rank | arctic | RotSQ | ndcg | fiqa,quora100k | -0.001 | [-0.014, +0.012] |
| C: general non-MRL, low rank | arctic | RotSQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.162 | [+0.154, +0.170] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall | dbpedia100k,fiqa,quora100k | -0.114 | [-0.122, -0.105] |
| C: general non-MRL, low rank | arctic | RaBitQ | ndcg | fiqa,quora100k | -0.014 | [-0.026, -0.002] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.094 | [+0.086, +0.101] |
| C: general non-MRL, low rank | arctic | SQ | recall | dbpedia100k,fiqa,quora100k | -0.075 | [-0.083, -0.066] |
| C: general non-MRL, low rank | arctic | SQ | ndcg | fiqa,quora100k | -0.032 | [-0.044, -0.020] |
| C: general non-MRL, low rank | arctic | SQ | recall_slice | dbpedia100k,fiqa,quora100k | +0.087 | [+0.079, +0.095] |
| C: general non-MRL, low rank | bge | OSQ | recall | fiqa | -0.084 | [-0.097, -0.072] |
| C: general non-MRL, low rank | bge | OSQ | ndcg | fiqa | -0.013 | [-0.025, +0.000] |
| C: general non-MRL, low rank | bge | OSQ | recall_slice | fiqa | +0.057 | [+0.047, +0.068] |
| C: general non-MRL, low rank | bge | RotSQ | recall | fiqa | +0.014 | [+0.001, +0.027] |
| C: general non-MRL, low rank | bge | RotSQ | ndcg | fiqa | +0.016 | [+0.000, +0.032] |
| C: general non-MRL, low rank | bge | RotSQ | recall_slice | fiqa | +0.139 | [+0.127, +0.151] |
| C: general non-MRL, low rank | bge | RaBitQ | recall | fiqa | -0.047 | [-0.060, -0.033] |
| C: general non-MRL, low rank | bge | RaBitQ | ndcg | fiqa | -0.010 | [-0.027, +0.006] |
| C: general non-MRL, low rank | bge | RaBitQ | recall_slice | fiqa | +0.088 | [+0.076, +0.100] |
| C: general non-MRL, low rank | bge | SQ | recall | fiqa | +0.004 | [-0.009, +0.018] |
| C: general non-MRL, low rank | bge | SQ | ndcg | fiqa | +0.002 | [-0.013, +0.018] |
| C: general non-MRL, low rank | bge | SQ | recall_slice | fiqa | +0.110 | [+0.097, +0.123] |
| A*: E5 + centring | e5-center | OSQ | recall | fiqa | -0.180 | [-0.196, -0.165] |
| A*: E5 + centring | e5-center | OSQ | ndcg | fiqa | -0.031 | [-0.050, -0.013] |
| A*: E5 + centring | e5-center | OSQ | recall_slice | fiqa | +0.125 | [+0.111, +0.139] |
| A*: E5 + centring | e5-center | RotSQ | recall | fiqa | -0.194 | [-0.210, -0.178] |
| A*: E5 + centring | e5-center | RotSQ | ndcg | fiqa | -0.022 | [-0.040, -0.003] |
| A*: E5 + centring | e5-center | RotSQ | recall_slice | fiqa | +0.100 | [+0.085, +0.115] |
| A*: E5 + centring | e5-center | RaBitQ | recall | fiqa | -0.178 | [-0.195, -0.162] |
| A*: E5 + centring | e5-center | RaBitQ | ndcg | fiqa | -0.028 | [-0.046, -0.010] |
| A*: E5 + centring | e5-center | RaBitQ | recall_slice | fiqa | +0.122 | [+0.107, +0.137] |
| A*: E5 + ABTT-10 | e5-abtt10 | OSQ | recall | fiqa | -0.185 | [-0.200, -0.170] |
| A*: E5 + ABTT-10 | e5-abtt10 | OSQ | ndcg | fiqa | -0.031 | [-0.051, -0.013] |
| A*: E5 + ABTT-10 | e5-abtt10 | OSQ | recall_slice | fiqa | +0.110 | [+0.097, +0.124] |
| A*: E5 + ABTT-10 | e5-abtt10 | RotSQ | recall | fiqa | -0.189 | [-0.204, -0.173] |
| A*: E5 + ABTT-10 | e5-abtt10 | RotSQ | ndcg | fiqa | -0.047 | [-0.068, -0.027] |
| A*: E5 + ABTT-10 | e5-abtt10 | RotSQ | recall_slice | fiqa | +0.108 | [+0.095, +0.122] |
| A*: E5 + ABTT-10 | e5-abtt10 | RaBitQ | recall | fiqa | -0.171 | [-0.188, -0.154] |
| A*: E5 + ABTT-10 | e5-abtt10 | RaBitQ | ndcg | fiqa | -0.043 | [-0.063, -0.025] |
| A*: E5 + ABTT-10 | e5-abtt10 | RaBitQ | recall_slice | fiqa | +0.123 | [+0.109, +0.135] |
| A*: E5 + whitening | e5-whiten | OSQ | recall | fiqa | -0.207 | [-0.223, -0.191] |
| A*: E5 + whitening | e5-whiten | OSQ | ndcg | fiqa | -0.065 | [-0.086, -0.046] |
| A*: E5 + whitening | e5-whiten | OSQ | recall_slice | fiqa | +0.115 | [+0.095, +0.134] |
| A*: E5 + whitening | e5-whiten | RotSQ | recall | fiqa | -0.284 | [-0.307, -0.263] |
| A*: E5 + whitening | e5-whiten | RotSQ | ndcg | fiqa | -0.056 | [-0.076, -0.038] |
| A*: E5 + whitening | e5-whiten | RotSQ | recall_slice | fiqa | +0.088 | [+0.072, +0.102] |
| A*: E5 + whitening | e5-whiten | RaBitQ | recall | fiqa | -0.273 | [-0.294, -0.253] |
| A*: E5 + whitening | e5-whiten | RaBitQ | ndcg | fiqa | -0.058 | [-0.077, -0.040] |
| A*: E5 + whitening | e5-whiten | RaBitQ | recall_slice | fiqa | +0.101 | [+0.086, +0.116] |

## Slicing method: variance

| class | model | quantizer | metric | datasets | delta | 95% CI |
|---|---|---|---|---|---|---|
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall | arguana,fiqa,scidocs | -0.185 | [-0.194, -0.176] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | ndcg | arguana,fiqa,scidocs | -0.046 | [-0.058, -0.034] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall_slice | arguana,fiqa,scidocs | +0.092 | [+0.085, +0.100] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall | arguana,fiqa,scidocs | -0.010 | [-0.019, -0.001] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | ndcg | arguana,fiqa,scidocs | +0.015 | [+0.001, +0.028] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall_slice | arguana,fiqa,scidocs | +0.199 | [+0.190, +0.209] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall | arguana,fiqa,scidocs | +0.000 | [-0.009, +0.009] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | ndcg | arguana,fiqa,scidocs | -0.000 | [-0.014, +0.014] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall_slice | arguana,fiqa,scidocs | +0.197 | [+0.188, +0.206] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall | arguana,fiqa,scidocs | +0.019 | [+0.010, +0.028] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | ndcg | arguana,fiqa,scidocs | +0.002 | [-0.010, +0.014] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall_slice | arguana,fiqa,scidocs | +0.168 | [+0.159, +0.176] |
| B: MRL-trained | nomic | OSQ | recall | arguana,fiqa,scidocs | -0.060 | [-0.066, -0.053] |
| B: MRL-trained | nomic | OSQ | ndcg | arguana,fiqa,scidocs | -0.010 | [-0.017, -0.003] |
| B: MRL-trained | nomic | OSQ | recall_slice | arguana,fiqa,scidocs | +0.055 | [+0.049, +0.061] |
| B: MRL-trained | nomic | RotSQ | recall | arguana,fiqa,scidocs | -0.000 | [-0.007, +0.008] |
| B: MRL-trained | nomic | RotSQ | ndcg | arguana,fiqa,scidocs | +0.002 | [-0.006, +0.011] |
| B: MRL-trained | nomic | RotSQ | recall_slice | arguana,fiqa,scidocs | +0.095 | [+0.089, +0.102] |
| B: MRL-trained | nomic | RaBitQ | recall | arguana,fiqa,scidocs | -0.021 | [-0.028, -0.013] |
| B: MRL-trained | nomic | RaBitQ | ndcg | arguana,fiqa,scidocs | -0.001 | [-0.010, +0.009] |
| B: MRL-trained | nomic | RaBitQ | recall_slice | arguana,fiqa,scidocs | +0.078 | [+0.072, +0.085] |
| B: MRL-trained | nomic | SQ | recall | arguana,fiqa,scidocs | -0.002 | [-0.010, +0.005] |
| B: MRL-trained | nomic | SQ | ndcg | arguana,fiqa,scidocs | -0.006 | [-0.013, +0.002] |
| B: MRL-trained | nomic | SQ | recall_slice | arguana,fiqa,scidocs | +0.077 | [+0.070, +0.084] |
| B: MRL-trained | jina | OSQ | recall | arguana,fiqa,scidocs | +0.014 | [+0.010, +0.019] |
| B: MRL-trained | jina | OSQ | ndcg | arguana,fiqa,scidocs | +0.004 | [-0.002, +0.010] |
| B: MRL-trained | jina | OSQ | recall_slice | arguana,fiqa,scidocs | +0.031 | [+0.026, +0.036] |
| B: MRL-trained | jina | RotSQ | recall | arguana,fiqa,scidocs | +0.055 | [+0.050, +0.060] |
| B: MRL-trained | jina | RotSQ | ndcg | arguana,fiqa,scidocs | +0.004 | [-0.003, +0.011] |
| B: MRL-trained | jina | RotSQ | recall_slice | arguana,fiqa,scidocs | +0.073 | [+0.067, +0.079] |
| B: MRL-trained | jina | RaBitQ | recall | arguana,fiqa,scidocs | +0.034 | [+0.029, +0.040] |
| B: MRL-trained | jina | RaBitQ | ndcg | arguana,fiqa,scidocs | +0.007 | [-0.000, +0.014] |
| B: MRL-trained | jina | RaBitQ | recall_slice | arguana,fiqa,scidocs | +0.057 | [+0.051, +0.062] |
| B: MRL-trained | jina | SQ | recall | arguana,fiqa,scidocs | +0.054 | [+0.049, +0.059] |
| B: MRL-trained | jina | SQ | ndcg | arguana,fiqa,scidocs | +0.008 | [+0.002, +0.014] |
| B: MRL-trained | jina | SQ | recall_slice | arguana,fiqa,scidocs | +0.067 | [+0.062, +0.073] |
| C: general non-MRL, low rank | gte | OSQ | recall | fiqa,quora100k | -0.032 | [-0.039, -0.025] |
| C: general non-MRL, low rank | gte | OSQ | ndcg | fiqa,quora100k | -0.004 | [-0.011, +0.003] |
| C: general non-MRL, low rank | gte | OSQ | recall_slice | fiqa,quora100k | +0.051 | [+0.045, +0.058] |
| C: general non-MRL, low rank | gte | RotSQ | recall | fiqa,quora100k | -0.009 | [-0.017, -0.002] |
| C: general non-MRL, low rank | gte | RotSQ | ndcg | fiqa,quora100k | +0.006 | [-0.003, +0.014] |
| C: general non-MRL, low rank | gte | RotSQ | recall_slice | fiqa,quora100k | +0.062 | [+0.054, +0.069] |
| C: general non-MRL, low rank | gte | RaBitQ | recall | fiqa,quora100k | -0.020 | [-0.028, -0.012] |
| C: general non-MRL, low rank | gte | RaBitQ | ndcg | fiqa,quora100k | +0.000 | [-0.008, +0.008] |
| C: general non-MRL, low rank | gte | RaBitQ | recall_slice | fiqa,quora100k | +0.053 | [+0.046, +0.060] |
| C: general non-MRL, low rank | gte | SQ | recall | fiqa,quora100k | -0.015 | [-0.023, -0.007] |
| C: general non-MRL, low rank | gte | SQ | ndcg | fiqa,quora100k | -0.003 | [-0.011, +0.005] |
| C: general non-MRL, low rank | gte | SQ | recall_slice | fiqa,quora100k | +0.039 | [+0.031, +0.047] |
| C: general non-MRL, low rank | arctic | OSQ | recall | fiqa,quora100k | -0.088 | [-0.097, -0.079] |
| C: general non-MRL, low rank | arctic | OSQ | ndcg | fiqa,quora100k | +0.005 | [-0.006, +0.017] |
| C: general non-MRL, low rank | arctic | OSQ | recall_slice | fiqa,quora100k | +0.076 | [+0.068, +0.085] |
| C: general non-MRL, low rank | arctic | RotSQ | recall | fiqa,quora100k | -0.015 | [-0.025, -0.004] |
| C: general non-MRL, low rank | arctic | RotSQ | ndcg | fiqa,quora100k | +0.016 | [+0.006, +0.027] |
| C: general non-MRL, low rank | arctic | RotSQ | recall_slice | fiqa,quora100k | +0.139 | [+0.130, +0.148] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall | fiqa,quora100k | -0.095 | [-0.105, -0.084] |
| C: general non-MRL, low rank | arctic | RaBitQ | ndcg | fiqa,quora100k | +0.010 | [-0.001, +0.022] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall_slice | fiqa,quora100k | +0.079 | [+0.070, +0.087] |
| C: general non-MRL, low rank | arctic | SQ | recall | fiqa,quora100k | -0.062 | [-0.072, -0.053] |
| C: general non-MRL, low rank | arctic | SQ | ndcg | fiqa,quora100k | -0.011 | [-0.022, +0.001] |
| C: general non-MRL, low rank | arctic | SQ | recall_slice | fiqa,quora100k | +0.072 | [+0.063, +0.080] |
| C: general non-MRL, low rank | bge | OSQ | recall | fiqa | -0.077 | [-0.090, -0.064] |
| C: general non-MRL, low rank | bge | OSQ | ndcg | fiqa | -0.017 | [-0.031, -0.004] |
| C: general non-MRL, low rank | bge | OSQ | recall_slice | fiqa | +0.057 | [+0.047, +0.068] |
| C: general non-MRL, low rank | bge | RotSQ | recall | fiqa | +0.027 | [+0.012, +0.041] |
| C: general non-MRL, low rank | bge | RotSQ | ndcg | fiqa | +0.023 | [+0.004, +0.040] |
| C: general non-MRL, low rank | bge | RotSQ | recall_slice | fiqa | +0.136 | [+0.123, +0.149] |
| C: general non-MRL, low rank | bge | RaBitQ | recall | fiqa | -0.041 | [-0.056, -0.026] |
| C: general non-MRL, low rank | bge | RaBitQ | ndcg | fiqa | -0.015 | [-0.032, +0.002] |
| C: general non-MRL, low rank | bge | RaBitQ | recall_slice | fiqa | +0.083 | [+0.070, +0.095] |
| C: general non-MRL, low rank | bge | SQ | recall | fiqa | +0.015 | [+0.002, +0.028] |
| C: general non-MRL, low rank | bge | SQ | ndcg | fiqa | +0.001 | [-0.014, +0.016] |
| C: general non-MRL, low rank | bge | SQ | recall_slice | fiqa | +0.111 | [+0.098, +0.123] |
| A*: E5 + centring | e5-center | OSQ | recall | fiqa | -0.190 | [-0.206, -0.175] |
| A*: E5 + centring | e5-center | OSQ | ndcg | fiqa | -0.080 | [-0.103, -0.057] |
| A*: E5 + centring | e5-center | OSQ | recall_slice | fiqa | +0.105 | [+0.093, +0.119] |
| A*: E5 + centring | e5-center | RotSQ | recall | fiqa | -0.194 | [-0.209, -0.178] |
| A*: E5 + centring | e5-center | RotSQ | ndcg | fiqa | -0.075 | [-0.096, -0.057] |
| A*: E5 + centring | e5-center | RotSQ | recall_slice | fiqa | +0.088 | [+0.074, +0.102] |
| A*: E5 + centring | e5-center | RaBitQ | recall | fiqa | -0.182 | [-0.198, -0.166] |
| A*: E5 + centring | e5-center | RaBitQ | ndcg | fiqa | -0.085 | [-0.107, -0.065] |
| A*: E5 + centring | e5-center | RaBitQ | recall_slice | fiqa | +0.106 | [+0.092, +0.121] |
| A*: E5 + ABTT-10 | e5-abtt10 | OSQ | recall | fiqa | -0.184 | [-0.200, -0.168] |
| A*: E5 + ABTT-10 | e5-abtt10 | OSQ | ndcg | fiqa | -0.048 | [-0.064, -0.032] |
| A*: E5 + ABTT-10 | e5-abtt10 | OSQ | recall_slice | fiqa | +0.111 | [+0.097, +0.125] |
| A*: E5 + ABTT-10 | e5-abtt10 | RotSQ | recall | fiqa | -0.188 | [-0.206, -0.170] |
| A*: E5 + ABTT-10 | e5-abtt10 | RotSQ | ndcg | fiqa | -0.051 | [-0.068, -0.034] |
| A*: E5 + ABTT-10 | e5-abtt10 | RotSQ | recall_slice | fiqa | +0.106 | [+0.091, +0.120] |
| A*: E5 + ABTT-10 | e5-abtt10 | RaBitQ | recall | fiqa | -0.173 | [-0.189, -0.156] |
| A*: E5 + ABTT-10 | e5-abtt10 | RaBitQ | ndcg | fiqa | -0.058 | [-0.074, -0.041] |
| A*: E5 + ABTT-10 | e5-abtt10 | RaBitQ | recall_slice | fiqa | +0.118 | [+0.104, +0.131] |
| A*: E5 + whitening | e5-whiten | OSQ | recall | fiqa | -0.174 | [-0.204, -0.146] |
| A*: E5 + whitening | e5-whiten | OSQ | ndcg | fiqa | -0.066 | [-0.086, -0.045] |
| A*: E5 + whitening | e5-whiten | OSQ | recall_slice | fiqa | +0.083 | [+0.062, +0.106] |
| A*: E5 + whitening | e5-whiten | RotSQ | recall | fiqa | -0.240 | [-0.260, -0.220] |
| A*: E5 + whitening | e5-whiten | RotSQ | ndcg | fiqa | -0.058 | [-0.079, -0.039] |
| A*: E5 + whitening | e5-whiten | RotSQ | recall_slice | fiqa | +0.109 | [+0.095, +0.123] |
| A*: E5 + whitening | e5-whiten | RaBitQ | recall | fiqa | -0.230 | [-0.250, -0.210] |
| A*: E5 + whitening | e5-whiten | RaBitQ | ndcg | fiqa | -0.060 | [-0.079, -0.040] |
| A*: E5 + whitening | e5-whiten | RaBitQ | recall_slice | fiqa | +0.104 | [+0.091, +0.117] |

## Slicing method: prefix

| class | model | quantizer | metric | datasets | delta | 95% CI |
|---|---|---|---|---|---|---|
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall | arguana,fiqa,scidocs | -0.190 | [-0.199, -0.180] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | ndcg | arguana,fiqa,scidocs | -0.052 | [-0.064, -0.039] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall_slice | arguana,fiqa,scidocs | +0.099 | [+0.091, +0.107] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall | arguana,fiqa,scidocs | -0.016 | [-0.026, -0.007] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | ndcg | arguana,fiqa,scidocs | +0.007 | [-0.006, +0.021] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall_slice | arguana,fiqa,scidocs | +0.182 | [+0.173, +0.191] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall | arguana,fiqa,scidocs | -0.006 | [-0.015, +0.003] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | ndcg | arguana,fiqa,scidocs | -0.002 | [-0.015, +0.012] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall_slice | arguana,fiqa,scidocs | +0.179 | [+0.170, +0.188] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall | arguana,fiqa,scidocs | +0.011 | [+0.002, +0.020] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | ndcg | arguana,fiqa,scidocs | -0.005 | [-0.018, +0.007] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall_slice | arguana,fiqa,scidocs | +0.154 | [+0.146, +0.163] |
| B: MRL-trained | nomic | OSQ | recall | arguana,fiqa,scidocs | -0.056 | [-0.062, -0.050] |
| B: MRL-trained | nomic | OSQ | ndcg | arguana,fiqa,scidocs | -0.006 | [-0.013, +0.000] |
| B: MRL-trained | nomic | OSQ | recall_slice | arguana,fiqa,scidocs | +0.050 | [+0.043, +0.055] |
| B: MRL-trained | nomic | RotSQ | recall | arguana,fiqa,scidocs | +0.004 | [-0.003, +0.011] |
| B: MRL-trained | nomic | RotSQ | ndcg | arguana,fiqa,scidocs | +0.005 | [-0.003, +0.012] |
| B: MRL-trained | nomic | RotSQ | recall_slice | arguana,fiqa,scidocs | +0.095 | [+0.088, +0.103] |
| B: MRL-trained | nomic | RaBitQ | recall | arguana,fiqa,scidocs | -0.019 | [-0.026, -0.012] |
| B: MRL-trained | nomic | RaBitQ | ndcg | arguana,fiqa,scidocs | +0.005 | [-0.004, +0.013] |
| B: MRL-trained | nomic | RaBitQ | recall_slice | arguana,fiqa,scidocs | +0.076 | [+0.069, +0.083] |
| B: MRL-trained | nomic | SQ | recall | arguana,fiqa,scidocs | -0.004 | [-0.011, +0.003] |
| B: MRL-trained | nomic | SQ | ndcg | arguana,fiqa,scidocs | -0.005 | [-0.013, +0.003] |
| B: MRL-trained | nomic | SQ | recall_slice | arguana,fiqa,scidocs | +0.069 | [+0.062, +0.076] |
| B: MRL-trained | jina | OSQ | recall | arguana,fiqa,scidocs | +0.019 | [+0.014, +0.024] |
| B: MRL-trained | jina | OSQ | ndcg | arguana,fiqa,scidocs | +0.004 | [-0.002, +0.010] |
| B: MRL-trained | jina | OSQ | recall_slice | arguana,fiqa,scidocs | +0.032 | [+0.028, +0.037] |
| B: MRL-trained | jina | RotSQ | recall | arguana,fiqa,scidocs | +0.055 | [+0.049, +0.060] |
| B: MRL-trained | jina | RotSQ | ndcg | arguana,fiqa,scidocs | +0.006 | [-0.001, +0.013] |
| B: MRL-trained | jina | RotSQ | recall_slice | arguana,fiqa,scidocs | +0.073 | [+0.067, +0.078] |
| B: MRL-trained | jina | RaBitQ | recall | arguana,fiqa,scidocs | +0.032 | [+0.026, +0.038] |
| B: MRL-trained | jina | RaBitQ | ndcg | arguana,fiqa,scidocs | +0.008 | [+0.001, +0.015] |
| B: MRL-trained | jina | RaBitQ | recall_slice | arguana,fiqa,scidocs | +0.051 | [+0.046, +0.057] |
| B: MRL-trained | jina | SQ | recall | arguana,fiqa,scidocs | +0.056 | [+0.051, +0.061] |
| B: MRL-trained | jina | SQ | ndcg | arguana,fiqa,scidocs | +0.008 | [+0.002, +0.014] |
| B: MRL-trained | jina | SQ | recall_slice | arguana,fiqa,scidocs | +0.067 | [+0.062, +0.073] |
| C: general non-MRL, low rank | gte | OSQ | recall | fiqa,quora100k | -0.070 | [-0.079, -0.062] |
| C: general non-MRL, low rank | gte | OSQ | ndcg | fiqa,quora100k | -0.006 | [-0.014, +0.002] |
| C: general non-MRL, low rank | gte | OSQ | recall_slice | fiqa,quora100k | +0.043 | [+0.035, +0.050] |
| C: general non-MRL, low rank | gte | RotSQ | recall | fiqa,quora100k | -0.036 | [-0.045, -0.028] |
| C: general non-MRL, low rank | gte | RotSQ | ndcg | fiqa,quora100k | +0.006 | [-0.003, +0.015] |
| C: general non-MRL, low rank | gte | RotSQ | recall_slice | fiqa,quora100k | +0.075 | [+0.067, +0.082] |
| C: general non-MRL, low rank | gte | RaBitQ | recall | fiqa,quora100k | -0.050 | [-0.059, -0.042] |
| C: general non-MRL, low rank | gte | RaBitQ | ndcg | fiqa,quora100k | -0.001 | [-0.010, +0.008] |
| C: general non-MRL, low rank | gte | RaBitQ | recall_slice | fiqa,quora100k | +0.065 | [+0.058, +0.072] |
| C: general non-MRL, low rank | gte | SQ | recall | fiqa,quora100k | -0.018 | [-0.026, -0.010] |
| C: general non-MRL, low rank | gte | SQ | ndcg | fiqa,quora100k | -0.001 | [-0.010, +0.008] |
| C: general non-MRL, low rank | gte | SQ | recall_slice | fiqa,quora100k | +0.077 | [+0.068, +0.086] |
| C: general non-MRL, low rank | arctic | OSQ | recall | fiqa,quora100k | -0.089 | [-0.099, -0.079] |
| C: general non-MRL, low rank | arctic | OSQ | ndcg | fiqa,quora100k | -0.011 | [-0.021, +0.000] |
| C: general non-MRL, low rank | arctic | OSQ | recall_slice | fiqa,quora100k | +0.083 | [+0.075, +0.091] |
| C: general non-MRL, low rank | arctic | RotSQ | recall | fiqa,quora100k | -0.015 | [-0.026, -0.004] |
| C: general non-MRL, low rank | arctic | RotSQ | ndcg | fiqa,quora100k | +0.004 | [-0.008, +0.015] |
| C: general non-MRL, low rank | arctic | RotSQ | recall_slice | fiqa,quora100k | +0.149 | [+0.139, +0.158] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall | fiqa,quora100k | -0.093 | [-0.103, -0.082] |
| C: general non-MRL, low rank | arctic | RaBitQ | ndcg | fiqa,quora100k | -0.007 | [-0.018, +0.003] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall_slice | fiqa,quora100k | +0.078 | [+0.069, +0.086] |
| C: general non-MRL, low rank | arctic | SQ | recall | fiqa,quora100k | -0.062 | [-0.072, -0.053] |
| C: general non-MRL, low rank | arctic | SQ | ndcg | fiqa,quora100k | -0.024 | [-0.035, -0.013] |
| C: general non-MRL, low rank | arctic | SQ | recall_slice | fiqa,quora100k | +0.072 | [+0.064, +0.081] |
| C: general non-MRL, low rank | bge | OSQ | recall | fiqa | -0.085 | [-0.097, -0.073] |
| C: general non-MRL, low rank | bge | OSQ | ndcg | fiqa | -0.017 | [-0.029, -0.005] |
| C: general non-MRL, low rank | bge | OSQ | recall_slice | fiqa | +0.059 | [+0.049, +0.069] |
| C: general non-MRL, low rank | bge | RotSQ | recall | fiqa | +0.016 | [+0.003, +0.028] |
| C: general non-MRL, low rank | bge | RotSQ | ndcg | fiqa | +0.017 | [+0.000, +0.035] |
| C: general non-MRL, low rank | bge | RotSQ | recall_slice | fiqa | +0.140 | [+0.128, +0.152] |
| C: general non-MRL, low rank | bge | RaBitQ | recall | fiqa | -0.053 | [-0.065, -0.041] |
| C: general non-MRL, low rank | bge | RaBitQ | ndcg | fiqa | -0.023 | [-0.039, -0.008] |
| C: general non-MRL, low rank | bge | RaBitQ | recall_slice | fiqa | +0.084 | [+0.072, +0.096] |
| C: general non-MRL, low rank | bge | SQ | recall | fiqa | +0.002 | [-0.011, +0.015] |
| C: general non-MRL, low rank | bge | SQ | ndcg | fiqa | -0.008 | [-0.025, +0.007] |
| C: general non-MRL, low rank | bge | SQ | recall_slice | fiqa | +0.109 | [+0.095, +0.122] |

## Slicing method: pca

| class | model | quantizer | metric | datasets | delta | 95% CI |
|---|---|---|---|---|---|---|
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall | arguana,fiqa,nfcorpus,scidocs | -0.049 | [-0.056, -0.042] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | ndcg | arguana,fiqa,nfcorpus,scidocs | -0.011 | [-0.019, -0.003] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | OSQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.038 | [+0.031, +0.045] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.206 | [+0.198, +0.214] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | ndcg | arguana,fiqa,nfcorpus,scidocs | +0.066 | [+0.056, +0.077] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RotSQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.323 | [+0.316, +0.331] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.225 | [+0.217, +0.233] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | ndcg | arguana,fiqa,nfcorpus,scidocs | +0.066 | [+0.056, +0.076] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | RaBitQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.352 | [+0.344, +0.360] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.212 | [+0.204, +0.220] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | ndcg | arguana,fiqa,nfcorpus,scidocs | +0.064 | [+0.053, +0.076] |
| A: E5-like (non-MRL, flat, high eff-rank) | e5 | SQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.297 | [+0.289, +0.305] |
| B: MRL-trained | nomic | OSQ | recall | arguana,fiqa,nfcorpus,scidocs | -0.042 | [-0.048, -0.037] |
| B: MRL-trained | nomic | OSQ | ndcg | arguana,fiqa,nfcorpus,scidocs | -0.002 | [-0.007, +0.003] |
| B: MRL-trained | nomic | OSQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | -0.042 | [-0.047, -0.036] |
| B: MRL-trained | nomic | RotSQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.101 | [+0.096, +0.107] |
| B: MRL-trained | nomic | RotSQ | ndcg | arguana,fiqa,nfcorpus,scidocs | +0.014 | [+0.009, +0.020] |
| B: MRL-trained | nomic | RotSQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.106 | [+0.100, +0.111] |
| B: MRL-trained | nomic | RaBitQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.080 | [+0.074, +0.086] |
| B: MRL-trained | nomic | RaBitQ | ndcg | arguana,fiqa,nfcorpus,scidocs | +0.007 | [+0.001, +0.013] |
| B: MRL-trained | nomic | RaBitQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.084 | [+0.079, +0.089] |
| B: MRL-trained | nomic | SQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.001 | [-0.005, +0.008] |
| B: MRL-trained | nomic | SQ | ndcg | arguana,fiqa,nfcorpus,scidocs | -0.013 | [-0.020, -0.006] |
| B: MRL-trained | nomic | SQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.004 | [-0.003, +0.010] |
| B: MRL-trained | jina | OSQ | recall | arguana,fiqa,nfcorpus,scidocs | -0.065 | [-0.070, -0.060] |
| B: MRL-trained | jina | OSQ | ndcg | arguana,fiqa,nfcorpus,scidocs | -0.009 | [-0.014, -0.003] |
| B: MRL-trained | jina | OSQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | -0.065 | [-0.071, -0.060] |
| B: MRL-trained | jina | RotSQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.075 | [+0.070, +0.080] |
| B: MRL-trained | jina | RotSQ | ndcg | arguana,fiqa,nfcorpus,scidocs | +0.007 | [+0.001, +0.012] |
| B: MRL-trained | jina | RotSQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.076 | [+0.071, +0.081] |
| B: MRL-trained | jina | RaBitQ | recall | arguana,fiqa,nfcorpus,scidocs | +0.057 | [+0.052, +0.061] |
| B: MRL-trained | jina | RaBitQ | ndcg | arguana,fiqa,nfcorpus,scidocs | +0.004 | [-0.001, +0.010] |
| B: MRL-trained | jina | RaBitQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | +0.058 | [+0.054, +0.063] |
| B: MRL-trained | jina | SQ | recall | arguana,fiqa,nfcorpus,scidocs | -0.006 | [-0.012, +0.000] |
| B: MRL-trained | jina | SQ | ndcg | arguana,fiqa,nfcorpus,scidocs | -0.010 | [-0.017, -0.003] |
| B: MRL-trained | jina | SQ | recall_slice | arguana,fiqa,nfcorpus,scidocs | -0.007 | [-0.013, -0.001] |
| C: general non-MRL, low rank | gte | OSQ | recall | fiqa,quora100k | -0.022 | [-0.030, -0.015] |
| C: general non-MRL, low rank | gte | OSQ | ndcg | fiqa,quora100k | -0.003 | [-0.010, +0.004] |
| C: general non-MRL, low rank | gte | OSQ | recall_slice | fiqa,quora100k | -0.022 | [-0.029, -0.014] |
| C: general non-MRL, low rank | gte | RotSQ | recall | fiqa,quora100k | +0.064 | [+0.057, +0.071] |
| C: general non-MRL, low rank | gte | RotSQ | ndcg | fiqa,quora100k | +0.016 | [+0.009, +0.022] |
| C: general non-MRL, low rank | gte | RotSQ | recall_slice | fiqa,quora100k | +0.067 | [+0.060, +0.074] |
| C: general non-MRL, low rank | gte | RaBitQ | recall | fiqa,quora100k | +0.056 | [+0.049, +0.063] |
| C: general non-MRL, low rank | gte | RaBitQ | ndcg | fiqa,quora100k | +0.008 | [+0.002, +0.015] |
| C: general non-MRL, low rank | gte | RaBitQ | recall_slice | fiqa,quora100k | +0.059 | [+0.052, +0.066] |
| C: general non-MRL, low rank | gte | SQ | recall | fiqa,quora100k | -0.003 | [-0.012, +0.006] |
| C: general non-MRL, low rank | gte | SQ | ndcg | fiqa,quora100k | -0.026 | [-0.035, -0.017] |
| C: general non-MRL, low rank | gte | SQ | recall_slice | fiqa,quora100k | -0.002 | [-0.010, +0.007] |
| C: general non-MRL, low rank | arctic | OSQ | recall | fiqa,quora100k | -0.056 | [-0.065, -0.046] |
| C: general non-MRL, low rank | arctic | OSQ | ndcg | fiqa,quora100k | +0.015 | [+0.003, +0.027] |
| C: general non-MRL, low rank | arctic | OSQ | recall_slice | fiqa,quora100k | -0.032 | [-0.041, -0.024] |
| C: general non-MRL, low rank | arctic | RotSQ | recall | fiqa,quora100k | +0.128 | [+0.119, +0.137] |
| C: general non-MRL, low rank | arctic | RotSQ | ndcg | fiqa,quora100k | +0.033 | [+0.023, +0.042] |
| C: general non-MRL, low rank | arctic | RotSQ | recall_slice | fiqa,quora100k | +0.170 | [+0.162, +0.179] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall | fiqa,quora100k | +0.046 | [+0.038, +0.055] |
| C: general non-MRL, low rank | arctic | RaBitQ | ndcg | fiqa,quora100k | +0.035 | [+0.024, +0.047] |
| C: general non-MRL, low rank | arctic | RaBitQ | recall_slice | fiqa,quora100k | +0.096 | [+0.088, +0.105] |
| C: general non-MRL, low rank | arctic | SQ | recall | fiqa,quora100k | -0.016 | [-0.025, -0.007] |
| C: general non-MRL, low rank | arctic | SQ | ndcg | fiqa,quora100k | -0.005 | [-0.016, +0.007] |
| C: general non-MRL, low rank | arctic | SQ | recall_slice | fiqa,quora100k | +0.010 | [+0.001, +0.019] |
| C: general non-MRL, low rank | bge | OSQ | recall | fiqa | -0.092 | [-0.104, -0.080] |
| C: general non-MRL, low rank | bge | OSQ | ndcg | fiqa | -0.015 | [-0.028, -0.002] |
| C: general non-MRL, low rank | bge | OSQ | recall_slice | fiqa | -0.096 | [-0.109, -0.084] |
| C: general non-MRL, low rank | bge | RotSQ | recall | fiqa | +0.142 | [+0.130, +0.153] |
| C: general non-MRL, low rank | bge | RotSQ | ndcg | fiqa | +0.035 | [+0.021, +0.048] |
| C: general non-MRL, low rank | bge | RotSQ | recall_slice | fiqa | +0.141 | [+0.130, +0.152] |
| C: general non-MRL, low rank | bge | RaBitQ | recall | fiqa | +0.085 | [+0.073, +0.098] |
| C: general non-MRL, low rank | bge | RaBitQ | ndcg | fiqa | -0.003 | [-0.017, +0.010] |
| C: general non-MRL, low rank | bge | RaBitQ | recall_slice | fiqa | +0.088 | [+0.076, +0.100] |
| C: general non-MRL, low rank | bge | SQ | recall | fiqa | -0.030 | [-0.043, -0.016] |
| C: general non-MRL, low rank | bge | SQ | ndcg | fiqa | -0.040 | [-0.058, -0.022] |
| C: general non-MRL, low rank | bge | SQ | recall_slice | fiqa | -0.029 | [-0.043, -0.015] |