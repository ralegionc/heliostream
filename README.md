# Heliostream

The Sun constantly blows a stream of charged particles into space. Now and then a strong gust hits Earth and shakes our planet's magnetic field. This is a **geomagnetic storm**. It can light up the sky, but it can also knock out power grids. In 1989 one left Quebec without power for nine hours.

A satellite 1.5 million km away, on the Sun's side of Earth, feels these gusts about an hour before we do. Heliostream takes its measurements and predicts how strong the storm will be over the next 1 to 6 hours.

There are two halves to this project: a **data pipeline** that collects and checks the measurements, and a **model** that makes the prediction.

## What it predicts

The strength of a storm is measured by a number called **Dst**. On a quiet day it's around 0. Below -50 there's a storm, and below -100 it's an intense one. So more negative is worse.

Two measurements from the satellite matter most: how fast the particles are moving, and which way their magnetic field points. If it points *south*, it connects with Earth's own field and energy pours in. If it points north, very little happens.

## Half one: the data pipeline

Data passes through these stages, and each one hands over to the next:

```
NASA / NOAA  ->  message queue  ->  database  ->  cleaning  ->  tests  ->  model
```

**Message queue (Kafka).** One program collects the data and another stores it. If they talked directly, a slow database would hold up the collector. So the collector drops messages into a queue, and the other program picks them up when it's ready. Kafka is a popular tool for this. There's also a simple version that uses ordinary files, so you can run the project without it.

**Database (DuckDB).** This stores the raw measurements exactly as they arrived. Keeping the raw data means you can always redo the later steps.

**Cleaning (dbt).** dbt runs a series of SQL queries in the right order. The first removes duplicates and sorts out the types. The next works out useful extras, such as the pressure of the solar wind.

**Tests.** This is my favourite part. After cleaning, 16 automatic tests run, plus a separate check for gaps and missing values. If something is wrong, the pipeline stops, and the model never sees the bad data.

A tool called Dagster runs all of this in order and shows you which step failed.

### The tests found something

I first tested everything on data I had simulated, and it all passed. Then I switched to ten years of real NASA data, and two checks failed.

**The first was a real problem in the data.** One test checks a simple fact from geometry: one part of an arrow can't be longer than the whole arrow. In 11 of the 87,371 hours, NASA's numbers said it was. NASA averages and rounds the two values separately, and when the field is very weak the rounding can push one past the other. I correct those hours now.

**The second was my own mistake.** A test complained about a 43-hour gap in the data. But satellites do go quiet sometimes. I had set the limit using my simulated data, which never had gaps. The data was fine and my rule was wrong, so I changed the rule.

Simulated data tells you whether your code works. Real data tells you whether your *assumptions* do.

## Half two: the model

I could have trained a neural network to go straight from measurements to Dst. I tried that, and it did badly. It was even worse than guessing "nothing will change". But I later found that my comparison wasn't fair, which I explain below.

But physicists have known since 1975 roughly how this works. Think of a leaky bucket. The solar wind pours energy in, and it slowly drains out:

```
change in storm strength = energy coming in - energy leaking out
```

The difficult part is knowing how fast it fills and drains at any moment. So that's the neural network's main job. It reads the last 24 hours and predicts those two numbers, and the equation does the rest, step by step into the future. The network may then adjust the answer, but by at most 25 nanotesla either way.

This is called a **physics-informed** model. The equation and that limit keep the network from straying far from what physics allows. The network is a **GRU**, a type that reads a sequence one step at a time and keeps a memory of what it has seen.

## How well does it work?

I trained it on the first 70% of the ten years, used the next 15% for tuning, and tested it on the last 15%. The order matters. With a random split, the model could learn from Tuesday and be tested on Monday, which would be cheating.

The numbers below show the typical size of the error, so smaller is better (they're in nanotesla, the unit of Dst):

| Method | All hours | Storm hours only |
|---|---|---|
| **Heliostream** | **8.2** | **19.9** |
| Simple straight-line formula (linear regression), no physics | 8.2 | 20.7 |
| The physics equation alone (its version from 2000) | 10.0 | 22.6 |
| "Nothing will change" | 9.7 | 26.2 |
| Neural network alone, not told the current Dst | 13.1 | 33.7 |

**Look at the second row.** A plain formula with no physics ties with Heliostream over all hours and is only a little worse in storms. I haven't tested whether that small gap is more than luck.

The last row isn't a fair fight either. Heliostream is told the current Dst, and that network wasn't. Knowing the current value turns out to be most of the advantage: without it, the plain formula gets 12.5 and 27.7. So I can't claim yet that the physics is what makes Heliostream good. The next step is to train the network again with the current Dst.

**It also says how sure it is.** Each prediction comes with a range that should contain the real value 90% of the time. To set the width, I looked at how wrong the model was on data it hadn't trained on and used that. This is called **conformal prediction**. In the test, the ranges were right 88.5% of the time, which is close.

## Try it yourself

You need Python 3.10 or newer. This version uses the built-in simulator, so it works without internet:

```bash
git clone https://github.com/ralegionc/heliostream
cd heliostream
pip install -e .
python -m heliostream train --source synthetic --model hybrid --epochs 35
python -m heliostream serve --demo
```

Then open http://127.0.0.1:8000 to see the live storm dashboard. Training takes a couple of minutes.

To run the data pipeline or use real NASA data, follow the [technical write-up](docs/TECHNICAL.md).

## What it can't do

- **Only the first hour is a real early warning.** That's how far ahead the satellite sees. For hours 2 to 6, the model assumes the solar wind stays as it is.
- **The biggest storms are the hardest,** and there are only a few in ten years to learn from.
- **It was tested on cleaned-up data.** NASA tidies these measurements afterwards. The live feed is messier, so expect worse results there.
- **The Kafka version has been used less** than the simple file version.

## Finding your way around the code

| Folder or file | What it does |
|---|---|
| `heliostream/models/physics.py` | The leaky bucket equation |
| `heliostream/models/hybrid.py` | The network and equation joined together |
| `heliostream/models/baseline.py` | The simpler methods I compared with |
| `data_engineering/` | The whole data pipeline |
| `data_engineering/dbt/` | The cleaning queries and data tests |
| `dashboard/index.html` | The live dashboard |

Start with `physics.py`. It's short, and everything else is built around it.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) explains every space and data term, walks through each layer, and lists the limits in full.
