# AEGIS 2.0 architecture diagnosis

The earlier experiments showed single-action PPO underperforming an every-tick traditional dispatcher.
The 04A controls show a separate cadence cost even when using the same reference objective. Switching
several vehicles together and sampling short futures did not close that gap on validation. Use the
simplest validated controller as the operating reference, and test a compact expert-initialized actor
over complete fleet strategies. See MILESTONE_04A_REPORT and the archived JSON foundation trials.
