# Data access

This repository contains **code and aggregate results only**. It contains no survey records.

The analysis uses individual-level Demographic and Health Survey (DHS) and Malaria Indicator Survey (MIS) files. The DHS Program distributes them free of charge to registered users, and they may not be passed to other researchers without its written consent. Do not commit them to this or any other repository.

## How to get the files

1. Register at <https://www.dhsprogram.com/data/> and request access to the seven countries below. State the research purpose in the request.
2. After approval, download for each survey:
   - the children's recode (**KR**), Stata format (`.DTA`)
   - the household recode (**HR**), Stata format (`.DTA`)
   - the geographic data (**GE**, GPS cluster file), where one is offered
3. Unzip them into the folder layout below, in the repository root.

```text
DHS_clean/
  <Country>/
    <Year>/
      KR/    BFKR81FL.DTA ...
      HR/    BFHR81FL.DTA ...
      GPS/   BFGE81FL.dbf ...
```

`DHS_clean/` is listed in `.gitignore`.

## Surveys

| Folder | Years (folder names) | Note |
| --- | --- | --- |
| `Burkina_Faso` | `2010`, `2014`, `2017-2018`, `2021` | |
| `Gambia` | `2013`, `2019-2020` | No GPS file for 2013 |
| `Mali` | `2010`, `2012-2013`, `2015`, `2018`, `2021` | 2010 has no children's recode and is excluded |
| `Mauritania` | `2019-2021` | |
| `Niger` | `2021` | |
| `Nigeria` | `2010`, `2015`, `2018`, `2021` | 2010 has no usable child age and contributes no children |
| `Senegal` | `2008-2009`, `2010`, `2012`, `2014`, `2015`, `2016`, `2017`, `2018`, `2019`, `2020-2021` | 2018 and 2019 have no RDT results and are excluded |

After exclusions, 23 survey waves contribute to the analysis. The survey-by-survey counts are in [`reports/phase1_dataset_lock.md`](reports/phase1_dataset_lock.md).

## Acknowledgement and displacement

Users of these data should follow the DHS Program's terms of use; the acknowledgement used for this work is in [`reports/dhs_acknowledgements.md`](reports/dhs_acknowledgements.md). The DHS Program displaces GPS cluster coordinates to protect respondents. This code uses location only as a coarse latitude band.
