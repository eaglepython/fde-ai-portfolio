### Sample trace (answer: 995.0, gold: 995.0)

**Question:** what was the increase in class a common stock issued and outstanding between years , in thousands?

| step | tool | args | observation |
|---|---|---|---|
| 1. find relevant evidence | `retrieve` | `{'q': 'what was the increase in class a common s` | ['table_2', 'text_16', 'table_6', 'table_5', 'table_4'] |
| 2. extract candidate numbers | `parse` | `{'from': 'retrieved'}` | [339235.0, 338240.0, -4.0, 0.4, 0.4, -3.0] |
| 3. apply subtract | `calc` | `{'op': 'subtract', 'a': 339235.0, 'b': 338240.0}` | 995.0 |