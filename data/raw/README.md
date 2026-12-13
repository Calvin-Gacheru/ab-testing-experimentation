Put the two datasets here, or run `bash scripts/get_data.sh`.

| File | Rows | Source |
|---|---:|---|
| `cookie_cats.csv` | 90,189 | Kaggle: yufengsui/mobile-games-ab-testing (Tactile Entertainment's Cookie Cats game) |
| `hillstrom.csv` | 64,000 | Kevin Hillstrom, *MineThatData E-Mail Analytics and Data Mining Challenge* (2008) |

Expected columns

- cookie_cats.csv: `userid, version, sum_gamerounds, retention_1, retention_7`
- hillstrom.csv: `recency, history_segment, history, mens, womens, zip_code, newbie, channel, segment, visit, conversion, spend`
