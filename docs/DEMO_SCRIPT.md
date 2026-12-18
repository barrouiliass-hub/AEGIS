# Classroom demonstration

## AEGIS 2.0 walkthrough

1. Start `main.py --mode planner_v4 --preset multiple --quality low`. Press H and J twice to compare
   cumulative 5-, 15-, and 30-tick probabilities on the same paused state.
2. Step, open E, and click two different alternatives. Contrast sampled damage,
   water use and final threat with subsequent observed damage. The eight-tick sample
   horizon and the six-tick control interval are different quantities.
3. Close E, enable L, and step through actual navigation. Alter wind or use **Place
   ignition** on a healthy cell. After the next recomputation, inspect the real changed plan.
4. Launch `--mode hybrid_v4 --preset wind` to examine real actor probabilities. Explain
   why selecting Traditional can be the learned action, and what constitutes explicit fallback.
5. Use C for simultaneous same-terrain controller metrics with one map, then B for the
   reserved results. Demonstration presets illustrate execution and are outside formal test sets.

Use the rate slider or manual **Step** to give each planner review time to finish. Low quality
retains all planner computations. The measured native runs and their pauses are in
`AEGIS_2_VALIDATION_REPORT.md`. Use `RUN_AEGIS_2.bat` for the validation-selected traditional controller.

## Milestone 03 modes

1. Launch `RUN_AEGIS.bat`. It opens the Multiple ignitions preset, seed 64, paused in
   Predictive PPO. Press **P** for presentation and **H** for the forecast. The timestamps
   distinguish observed fire from five-tick conditional future risk. Point out yellow to
   red encoding, the 1% display floor, and the no-additional-suppression assumption.
2. Step once and press **I**. Read the selected command, vehicle, available-action count
   and probability ranking. Explain that the critic estimates a return and cannot predict
   certain success. Step again several times and press **L** to show actual routes and targets.
   If the selected command is Hold or Maintain, explain its actual effect and continue.
3. Turn off the inspector and press **C**. This restarts three identical simulation setups
   at tick zero. Start the paired run. Switch landscapes using the three compare buttons
   while each controller continues using its own state at the same mission tick. Explain
   that live weather edits are broadcast to all runs. The current display is a demonstration.
4. Pause, step backward and return Live. Describe why the saved map is tied to its recorded
   forecast timestamp. Reset and cycle through the strong-wind, limited-water and terrain
   presets if time permits. Demonstration seeds do not belong to the formal test set.
5. Press **B** for the benchmark. Read the actual reserved-scenario preservation rates,
   water, suppression and predictive-minus-standard interval from the displayed evidence.
   Explain that an individual seed can differ from the aggregate and that a small advantage
   can be uncertain. If the traditional policy performs best in the live run, leave the
   result visible and compare it with the saved benchmark.

Fallbacks if an interactive demo is interrupted: open `experiments/m03/index.html` for the
offline evidence and use the captured native screenshots in `output/m03`. The app and
presentation data work offline after dependencies and checkpoints are installed.
