"""Build a tiny *randomly initialised* BERT + WordPiece tokenizer from local text.

Purpose: run the full transformer pipeline end-to-end (CI, laptops, no network) to verify the code path.
It is NOT meant to produce good predictions -- use a real Russian backbone (ruBERT) for that.
"""
from __future__ import annotations

from pathlib import Path

from ..data import Dialog


def make_tiny_backbone(dialogs: list[Dialog], out_dir: str, vocab_size: int = 3000, hidden: int = 64, layers: int = 2, heads: int = 2) -> str:
    from tokenizers import BertWordPieceTokenizer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    corpus = [m.text for d in dialogs for m in d.messages] + ["[фото] [ссылка] [имя] [адрес] [данные] [эмодзи] Покупатель Продавец цена ранг по величине последняя цена продавца нет"]
    wp = BertWordPieceTokenizer(lowercase=True, strip_accents=False, handle_chinese_chars=False)
    wp.train_from_iterator(corpus, vocab_size=vocab_size, min_frequency=1, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    wp.save_model(str(out))
    tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=True, strip_accents=False)
    tok.save_pretrained(str(out))
    cfg = BertConfig(vocab_size=len(tok), hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                     intermediate_size=hidden * 2, max_position_embeddings=512)
    BertModel(cfg).save_pretrained(str(out))
    return str(out)
