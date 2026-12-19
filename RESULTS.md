# qdrantrag benchmark results

- Corpus: 26 documents, 52 chunks (chunk_size=400, overlap=80)
- Vectors: TF-IDF, dim 812, L2-normalized
- Qdrant mode: in-memory (:memory:); points stored: 52
- Index time: 31.3 ms total (chunk 0.4 ms, embed 10.2 ms, Qdrant upsert 20.7 ms)

| Method | recall@1 | recall@3 | recall@5 | MRR | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| qdrant | 0.725 | 0.900 | 0.950 | 0.821 | 1.227 | 1.393 |
| bm25 | 0.700 | 0.850 | 0.950 | 0.804 | 0.144 | 0.198 |
| bruteforce | 0.725 | 0.900 | 0.950 | 0.821 | 0.402 | 0.464 |
| hybrid | 0.700 | 0.875 | 0.950 | 0.807 | 1.476 | 2.707 |

## Split by question kind (recall@1 / MRR)

| Method | Lexical R@1 | Lexical MRR | Paraphrase R@1 | Paraphrase MRR |
| --- | --- | --- | --- | --- |
| qdrant | 1.000 | 1.000 | 0.450 | 0.641 |
| bm25 | 0.950 | 0.975 | 0.450 | 0.633 |
| bruteforce | 1.000 | 1.000 | 0.450 | 0.641 |
| hybrid | 1.000 | 1.000 | 0.400 | 0.613 |

## Misses (gold not ranked first)

### qdrant (11 misses)

- P01 (paraphrase) "My parcel has not shown up yet. How many days should delivery normally take?" gold ['shipping-times'] at rank 7; top3 ['boot-sizing', 'order-tracking', 'clearance-final-sale']
- P02 (paraphrase) "I changed my mind about a jacket I have not worn. How long do I have to send it back?" gold ['returns-window'] at rank 4; top3 ['waterproof-care', 'warranty', 'price-match']
- P03 (paraphrase) "The warehouse has my returned boots. When will the money be back on my card?" gold ['refund-timing'] at rank 2; top3 ['boot-sizing', 'refund-timing', 'gift-cards']
- P09 (paraphrase) "I was given a prepaid card for my birthday. How can I see how much money is left on it?" gold ['gift-cards'] at rank 3; top3 ['loyalty-program', 'returns-window', 'gift-cards']
- P10 (paraphrase) "Do I get anything back for shopping here regularly, like money off later orders?" gold ['loyalty-program'] at rank 5; top3 ['group-orders', 'damaged-item', 'returns-window']
- P11 (paraphrase) "Another shop is selling the same boots for less this week. Can I get the difference back?" gold ['price-match'] at rank 2; top3 ['exchange-size', 'price-match', 'boot-sizing']
- P13 (paraphrase) "I live in Toronto. Can you send me a tent, and will I owe extra tax when it arrives?" gold ['international-shipping'] at rank 16; top3 ['tent-sizing', 'gift-wrapping', 'repair-service']
- P16 (paraphrase) "I only need a bear canister for one weekend trip. Can I borrow one instead of buying?" gold ['rental-program'] at rank 2; top3 ['damaged-item', 'rental-program', 'tent-sizing']
- P17 (paraphrase) "I am at university and money is tight. Is there a cheaper price for people in education?" gold ['student-discount'] at rank 2; top3 ['tent-sizing', 'student-discount', 'loyalty-program']
- P18 (paraphrase) "The box was crushed and the stove inside is dented. How do I get a replacement?" gold ['damaged-item'] at rank 2; top3 ['returns-window', 'damaged-item', 'order-tracking']
- P20 (paraphrase) "I need a headlamp today, not next week. Can I order now and collect it from a shop this afternoon?" gold ['store-pickup'] at rank 3; top3 ['returns-window', 'exchange-size', 'store-pickup']

### bm25 (12 misses)

- L01 (lexical) "How long does standard shipping take and what does it cost?" gold ['shipping-times'] at rank 2; top3 ['boot-sizing', 'shipping-times', 'price-match']
- P01 (paraphrase) "My parcel has not shown up yet. How many days should delivery normally take?" gold ['shipping-times'] at rank 5; top3 ['boot-sizing', 'order-tracking', 'clearance-final-sale']
- P02 (paraphrase) "I changed my mind about a jacket I have not worn. How long do I have to send it back?" gold ['returns-window'] at rank 4; top3 ['waterproof-care', 'gift-cards', 'warranty']
- P08 (paraphrase) "The main closure on my tent is broken. What will it cost to have it fixed and how long will it take?" gold ['repair-service'] at rank 7; top3 ['gift-cards', 'exchange-size', 'down-washing']
- P09 (paraphrase) "I was given a prepaid card for my birthday. How can I see how much money is left on it?" gold ['gift-cards'] at rank 2; top3 ['loyalty-program', 'gift-cards', 'returns-window']
- P10 (paraphrase) "Do I get anything back for shopping here regularly, like money off later orders?" gold ['loyalty-program'] at rank 4; top3 ['group-orders', 'damaged-item', 'returns-window']
- P11 (paraphrase) "Another shop is selling the same boots for less this week. Can I get the difference back?" gold ['price-match'] at rank 2; top3 ['exchange-size', 'price-match', 'boot-sizing']
- P13 (paraphrase) "I live in Toronto. Can you send me a tent, and will I owe extra tax when it arrives?" gold ['international-shipping'] at rank 17; top3 ['tent-sizing', 'gift-wrapping', 'damaged-item']
- P16 (paraphrase) "I only need a bear canister for one weekend trip. Can I borrow one instead of buying?" gold ['rental-program'] at rank 2; top3 ['damaged-item', 'rental-program', 'tent-sizing']
- P17 (paraphrase) "I am at university and money is tight. Is there a cheaper price for people in education?" gold ['student-discount'] at rank 2; top3 ['tent-sizing', 'student-discount', 'loyalty-program']
- P19 (paraphrase) "These boots are a size too small. Can I swap them without waiting weeks?" gold ['exchange-size'] at rank 2; top3 ['boot-sizing', 'exchange-size', 'repair-service']
- P20 (paraphrase) "I need a headlamp today, not next week. Can I order now and collect it from a shop this afternoon?" gold ['store-pickup'] at rank 4; top3 ['returns-window', 'damaged-item', 'exchange-size']

### bruteforce (11 misses)

- P01 (paraphrase) "My parcel has not shown up yet. How many days should delivery normally take?" gold ['shipping-times'] at rank 7; top3 ['boot-sizing', 'order-tracking', 'clearance-final-sale']
- P02 (paraphrase) "I changed my mind about a jacket I have not worn. How long do I have to send it back?" gold ['returns-window'] at rank 4; top3 ['waterproof-care', 'warranty', 'price-match']
- P03 (paraphrase) "The warehouse has my returned boots. When will the money be back on my card?" gold ['refund-timing'] at rank 2; top3 ['boot-sizing', 'refund-timing', 'gift-cards']
- P09 (paraphrase) "I was given a prepaid card for my birthday. How can I see how much money is left on it?" gold ['gift-cards'] at rank 3; top3 ['loyalty-program', 'returns-window', 'gift-cards']
- P10 (paraphrase) "Do I get anything back for shopping here regularly, like money off later orders?" gold ['loyalty-program'] at rank 5; top3 ['group-orders', 'damaged-item', 'returns-window']
- P11 (paraphrase) "Another shop is selling the same boots for less this week. Can I get the difference back?" gold ['price-match'] at rank 2; top3 ['exchange-size', 'price-match', 'boot-sizing']
- P13 (paraphrase) "I live in Toronto. Can you send me a tent, and will I owe extra tax when it arrives?" gold ['international-shipping'] at rank 16; top3 ['tent-sizing', 'gift-wrapping', 'repair-service']
- P16 (paraphrase) "I only need a bear canister for one weekend trip. Can I borrow one instead of buying?" gold ['rental-program'] at rank 2; top3 ['damaged-item', 'rental-program', 'tent-sizing']
- P17 (paraphrase) "I am at university and money is tight. Is there a cheaper price for people in education?" gold ['student-discount'] at rank 2; top3 ['tent-sizing', 'student-discount', 'loyalty-program']
- P18 (paraphrase) "The box was crushed and the stove inside is dented. How do I get a replacement?" gold ['damaged-item'] at rank 2; top3 ['returns-window', 'damaged-item', 'order-tracking']
- P20 (paraphrase) "I need a headlamp today, not next week. Can I order now and collect it from a shop this afternoon?" gold ['store-pickup'] at rank 3; top3 ['returns-window', 'exchange-size', 'store-pickup']

### hybrid (12 misses)

- P01 (paraphrase) "My parcel has not shown up yet. How many days should delivery normally take?" gold ['shipping-times'] at rank 6; top3 ['boot-sizing', 'order-tracking', 'clearance-final-sale']
- P02 (paraphrase) "I changed my mind about a jacket I have not worn. How long do I have to send it back?" gold ['returns-window'] at rank 4; top3 ['waterproof-care', 'warranty', 'gift-cards']
- P03 (paraphrase) "The warehouse has my returned boots. When will the money be back on my card?" gold ['refund-timing'] at rank 2; top3 ['boot-sizing', 'refund-timing', 'gift-cards']
- P08 (paraphrase) "The main closure on my tent is broken. What will it cost to have it fixed and how long will it take?" gold ['repair-service'] at rank 2; top3 ['gift-cards', 'repair-service', 'exchange-size']
- P09 (paraphrase) "I was given a prepaid card for my birthday. How can I see how much money is left on it?" gold ['gift-cards'] at rank 3; top3 ['loyalty-program', 'returns-window', 'gift-cards']
- P10 (paraphrase) "Do I get anything back for shopping here regularly, like money off later orders?" gold ['loyalty-program'] at rank 5; top3 ['group-orders', 'damaged-item', 'returns-window']
- P11 (paraphrase) "Another shop is selling the same boots for less this week. Can I get the difference back?" gold ['price-match'] at rank 2; top3 ['exchange-size', 'price-match', 'boot-sizing']
- P13 (paraphrase) "I live in Toronto. Can you send me a tent, and will I owe extra tax when it arrives?" gold ['international-shipping'] at rank 16; top3 ['tent-sizing', 'gift-wrapping', 'repair-service']
- P16 (paraphrase) "I only need a bear canister for one weekend trip. Can I borrow one instead of buying?" gold ['rental-program'] at rank 2; top3 ['damaged-item', 'rental-program', 'tent-sizing']
- P17 (paraphrase) "I am at university and money is tight. Is there a cheaper price for people in education?" gold ['student-discount'] at rank 2; top3 ['tent-sizing', 'student-discount', 'loyalty-program']
- P18 (paraphrase) "The box was crushed and the stove inside is dented. How do I get a replacement?" gold ['damaged-item'] at rank 2; top3 ['returns-window', 'damaged-item', 'order-tracking']
- P20 (paraphrase) "I need a headlamp today, not next week. Can I order now and collect it from a shop this afternoon?" gold ['store-pickup'] at rank 4; top3 ['returns-window', 'exchange-size', 'damaged-item']
