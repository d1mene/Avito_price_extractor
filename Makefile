PY ?= python
D  ?= data
export PYTHONPATH := src

test:            ## unit tests + offline transformer smoke test
	$(PY) -m pytest -q
recall:          ## candidate-generator recall = upper bound for every model
	$(PY) -m avito_price.cli recall $(D)/train.csv $(D)/val.csv
gbdt:            ## LightGBM scorer: val/test probs + 5-fold OOF over train+val (~3 min on 1 CPU)
	$(PY) -m avito_price.cli gbdt --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/gbdt --config configs/gbdt.yaml --refit-trainval --cv 5
charlr:          ## char n-gram logistic regression (~1 min)
	$(PY) -m avito_price.cli charlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/charlr --refit-trainval --cv 5
nn:              ## transformer reranker (GPU recommended); change --seed/--out for an ensemble
	$(PY) -m avito_price.cli nn --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/nn_base --config configs/nn_rubert_base.yaml
wordlr:          ## word n-gram LR over message + neighbouring turns
	$(PY) -m avito_price.cli scorer --model wordlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/wordlr --cv 5
stack:           ## stage 2 over OOF scores -> answer.csv (validated)
	$(PY) -m avito_price.cli stack --runs runs/gbdt runs/charlr runs/wordlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out answer.csv
blend:           ## weights + per-vertical thresholds on OOF(train+val); writes + validates answer.csv
	$(PY) -m avito_price.cli blend --runs runs/gbdt runs/charlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --oof --out answer.csv
analyze:
	$(PY) -m avito_price.cli analyze --run runs/gbdt --data $(D)/val.csv
