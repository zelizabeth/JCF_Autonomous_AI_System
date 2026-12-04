# Benchmark summary

## Mean per pipeline

| pipeline   |   keyword_recall |   first_hit_rank |   latency_ms |
|:-----------|-----------------:|-----------------:|-------------:|
| baseline   |             0.75 |             1.17 |        16.52 |
| docling    |             0.71 |             1.67 |        17.82 |

## keyword_recall per query

| query_id              |   baseline |   docling |
|:----------------------|-----------:|----------:|
| Q1_tabular_fines      |          1 |      1    |
| Q2_divisional_stats   |          1 |      1    |
| Q3_wanted_registry    |          1 |      1    |
| Q4_historical_murders |          0 |      0.67 |
| Q5_multi_row_section  |          0 |      0    |
| Q6_page_break_row     |          1 |      1    |
| Q7_ocr_only_fact      |          1 |      0    |
| Q8_column_mapping     |          1 |      1    |
