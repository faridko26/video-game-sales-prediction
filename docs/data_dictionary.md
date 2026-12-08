# Data dictionary

The raw file is `data/raw/vgchartz_raw.csv`. The processed file is `data/processed/modeling_dataset.csv`.

| Field | Meaning | Used as model input? |
|---|---|---|
| `Game` | Displayed game name | No |
| `Console` | Platform or console | Yes, one-hot encoded |
| `Publisher` | Listed publisher | Yes, one-hot encoded |
| `Developer` | Listed developer | Yes, one-hot encoded |
| `genre` | Genre assigned by the source | Yes, one-hot encoded |
| `Release Date` | Original release date text | Used to derive `release_year` |
| `release_year` | Parsed release year | Yes, numeric |
| `Total Sales` | Reported global sales text | Used to derive `sales_m` and `hit`, then excluded |
| `sales_m` | Total sales converted to millions | Target source, excluded from inputs |
| `hit` | 1 when `sales_m >= 1.0`, otherwise 0 | Target |
| `game_url` | Source game-page URL | Used for duplicate removal and checks |

Regional sales, shipped units, review scores, game URLs, and target-derived sales fields were not used as predictive inputs. Excluding sales fields prevents the model from receiving the answer it is supposed to predict.
