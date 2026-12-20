PY ?= python
D  ?= data
export PYTHONPATH := src

test:
	$(PY) -m pytest -q
recall:
	$(PY) -m avito_price.cli recall $(D)/train.csv $(D)/val.csv
gbdt:
	$(PY) -m avito_price.cli gbdt --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/gbdt --config configs/gbdt.yaml --refit-trainval --cv 5
charlr:
	$(PY) -m avito_price.cli charlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/charlr --refit-trainval --cv 5
nn:
	$(PY) -m avito_price.cli nn --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/nn_base --config configs/nn_rubert_base.yaml
wordlr:
	$(PY) -m avito_price.cli scorer --model wordlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out runs/wordlr --cv 5
stack:
	$(PY) -m avito_price.cli stack --runs runs/gbdt runs/charlr runs/wordlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --out answer.csv
blend:
	$(PY) -m avito_price.cli blend --runs runs/gbdt runs/charlr --train $(D)/train.csv --val $(D)/val.csv --test $(D)/test.csv --oof --out answer.csv
analyze:
	$(PY) -m avito_price.cli analyze --run runs/gbdt --data $(D)/val.csv
