from backend.tokenizer import Tokenizer, tokenize, tokenize_with_spans


def test_tokenize_rules():
    text = "2016年5月30日，GDP增长了3.5%，A-B和“人民”"
    assert tokenize(text) == [
        "2016", "年", "5", "月", "30", "日", "，", "gdp", "增", "长", "了",
        "3.5", "%", "，", "a-b", "和", "“", "人", "民", "”",
    ]


def test_spans_match_text():
    text = "科技是国之利器，GDP 增长 3.5%。"
    spans = tokenize_with_spans(text)
    assert "".join(text[s:e] for _, s, e in spans) == text.replace(" ", "")
    assert all(s < e for _, s, e in spans)


def test_round_trip_and_unk():
    tok = Tokenizer.build(["科技是国之利器", "人民生活赖之以好"], min_freq=1)
    assert tok.id_to_token[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    text = "科技是国之利器"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.encode("量子") == [tok.unk_id] * 2
    assert tok.decode([tok.bos_id, tok.eos_id, tok.pad_id] + ids) == text


def test_min_freq_and_save_load(tmp_path):
    tok = Tokenizer.build(["甲乙甲乙", "丙丁"], min_freq=2)
    assert tok.encode("甲乙") == [tok.token_to_id["甲"], tok.token_to_id["乙"]]
    assert tok.encode("丙") == [tok.unk_id]
    path = tmp_path / "tok.json"
    tok.save(path)
    again = Tokenizer.load(path)
    assert again.to_dict() == tok.to_dict()
    assert again.encode("甲乙甲") == tok.encode("甲乙甲")
