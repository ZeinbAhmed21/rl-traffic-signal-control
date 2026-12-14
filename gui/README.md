# Replay page

A recorded episode at four junctions, replayed for three controllers side by side: one HTML file, no libraries,
no server. Every number on the page comes from `data.json`; every attribution is an
integrated-gradients result computed on a decision the PPO policy actually took.

```
python gui/record_episode.py   # records the episode from SUMO -> gui/data.json (8.2 s on the machine in the README timing note)
python gui/build_page.py       # inlines data + CSS + script -> gui/index.html
```

`gui/index.html` is committed so the page opens straight from a clone; `data.json` is
committed with it so the page can be rebuilt without running the simulator.

`?frame=N` opens the page at a recorded frame, which is how the screenshots are taken.

The waiting figure on each plate is the waiting time of the vehicles present at that instant,
divided by how many are present. It is a live reading during the episode, not the trip-based
mean waiting time used in the report.
