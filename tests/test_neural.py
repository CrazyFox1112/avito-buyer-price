import unittest

from neural import make_context, gold_spans, SpanDataset, QUESTION


class ContextTests(unittest.TestCase):
    def test_byte_level_offsets_align_exact_price_without_outer_spaces(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
        from transformers import PreTrainedTokenizerFast
        row = {"vertical": "Services", "target": "13 000 ₽", "messages": [
            {"side": True, "text": "Цена 15 000 ₽."},
            {"side": False, "text": "Максимум 13 000 ₽ за работу"}]}
        context, _ = make_context(row, modern=True)
        backend = Tokenizer(models.BPE(unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.train_from_iterator([QUESTION, context], trainers.BpeTrainer(
            vocab_size=1000, special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]"]))
        backend.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", backend.token_to_id("[CLS]")),
                            ("[SEP]", backend.token_to_id("[SEP]"))])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                            cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]",
                                            model_input_names=["input_ids", "attention_mask"])
        raw = tokenizer(QUESTION, context, return_offsets_mapping=True)
        self.assertTrue(any(sequence == 1 and b > a and context[a].isspace()
                            for (a, b), sequence in zip(raw["offset_mapping"], raw.sequence_ids())))
        dataset = SpanDataset([row], tokenizer, max_length=256, training=True, modern=True)
        self.assertEqual(len(dataset), 1)
        feature, meta = dataset.features[0], dataset.meta[0]
        fragments = [context[meta["offsets"][a][0]:meta["offsets"][b][1]]
                     for a, b in feature["pairs"]]
        self.assertIn("13 000 ₽", fragments)
        self.assertTrue(all(meta["owners"][a] == 1 and meta["owners"][b] == 1
                            for a, b in feature["pairs"]))

    def test_removing_media_keeps_original_message_indices_and_exact_spans(self):
        row = {"vertical": "Goods", "messages": [
            {"side": False, "text": "<IMAGE> <VIDEO>"},
            {"side": True, "text": "За 14 тысяч"},
            {"side": False, "text": "За 12,5К заберу?"}]}
        text, buyers = make_context(row, modern=True)
        self.assertNotIn("<IMAGE>", text)
        self.assertEqual(len(buyers), 1)
        a, b, mi = buyers[0]
        self.assertEqual(mi, 2)
        self.assertEqual(text[a:b], row["messages"][mi]["text"])
        spans = gold_spans(text, buyers, "12,5К")
        self.assertEqual([text[x:y] for x, y in spans], ["12,5К"])


if __name__ == "__main__":
    unittest.main()
