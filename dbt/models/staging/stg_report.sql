-- Parquet files are named <filing year>_<week>_<part>: the year the reports were filed in.
select
    * exclude (filename),
    cast(regexp_extract(filename, '(\d{4})_[^/]*[.]parquet$', 1) as integer) as filing_year
from read_parquet('{{ var("data_dir") }}/reports/*.parquet', filename = true)
