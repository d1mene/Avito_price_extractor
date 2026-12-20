from avito_price.data import Dialog, validate_answer, write_answer


def test_roundtrip_leading_zeros_and_commas(tmp_path):
    ds = [Dialog("007", "Goods"), Dialog("008", "Goods"), Dialog("012", "Realty")]
    p = tmp_path / "answer.csv"
    write_answer({"007": "13 тысяч", "012": "12,5к"}, ds, p)
    txt = p.read_text(encoding="utf-8")
    assert txt.splitlines() == ["chat_id,target_price", "007,13 тысяч", "008,NONE", '012,"12,5к"']
    assert validate_answer(p, ds) == []


def test_validate_catches_problems(tmp_path):
    ds = [Dialog("1", "Goods"), Dialog("2", "Goods")]
    p = tmp_path / "a.csv"
    p.write_text("chat_id,target_price\n1,5\n1,6\n", encoding="utf-8")
    probs = validate_answer(p, ds)
    assert any("duplicate" in x for x in probs) and any("differs" in x for x in probs)


def test_duplicate_chat_ids_are_deduplicated_preferring_priced(tmp_path):
    import json

    from avito_price.data import load_dialogs

    pay = json.dumps([{"side": False, "text": "за 200"}])
    p = tmp_path / "t.csv"
    p.write_text(f"chat_id,vertical,payload,target\n1,Goods,{json.dumps(pay)[0]}{pay.replace(chr(34), chr(34) * 2)}{json.dumps(pay)[0]},NONE\n"
                 f"1,Goods,\"{pay.replace(chr(34), chr(34) * 2)}\",200\n2,Goods,\"{pay.replace(chr(34), chr(34) * 2)}\",NONE\n", encoding="utf-8")
    ds = load_dialogs(p)
    assert [d.chat_id for d in ds] == ["1", "2"] and ds[0].target == "200"
