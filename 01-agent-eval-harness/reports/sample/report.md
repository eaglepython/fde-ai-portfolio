# Evaluation report

- Dataset size: **60**
- Agent: **baseline**  |  Retriever: **tfidf** (k=5)  |  Judge: **numeric**
- Execution accuracy: **5.0%**
- Retrieval recall@5: **76.7%**

## Accuracy by question type

| Question type | Accuracy |
|---|---|
| add | 0.0% |
| divide | 11.8% |
| multi_step | 4.3% |
| multiply | 0.0% |
| subtract | 0.0% |
| table_average | 0.0% |

## Accuracy by evidence type

| Evidence | Accuracy |
|---|---|
| hybrid | 12.5% |
| table | 2.4% |
| text | 10.0% |

## Failure modes

| Mode | Count |
|---|---|
| correct | 3 |
| wrong_value | 34 |
| calculation_error | 14 |
| retrieval_miss | 9 |

![figures](figures.png)
