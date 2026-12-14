// Calibrated using the original ten phase bins. Ties prefer slice, then split.
static const char* select_plan(int k, int bin, bool use_phase) {
  if (k == 2) {
    static const char* by_phase[] = {"slice", "slice", "slice", "slice", "slice", "full", "slice", "slice", "slice", "slice"};
    return use_phase ? by_phase[bin] : "slice";
  }
  if (k == 4) {
    static const char* by_phase[] = {"slice", "slice", "split", "slice", "slice", "slice", "slice", "slice", "slice", "slice"};
    return use_phase ? by_phase[bin] : "slice";
  }
  if (k == 8) {
    static const char* by_phase[] = {"slice", "slice", "slice", "slice", "slice", "split", "full", "slice", "slice", "slice"};
    return use_phase ? by_phase[bin] : "slice";
  }
  if (k == 12) {
    static const char* by_phase[] = {"slice", "slice", "split", "full", "split", "slice", "slice", "slice", "slice", "slice"};
    return use_phase ? by_phase[bin] : "split";
  }
  if (k == 16) {
    static const char* by_phase[] = {"slice", "slice", "slice", "slice", "slice", "slice", "slice", "full", "slice", "slice"};
    return use_phase ? by_phase[bin] : "slice";
  }
  throw std::invalid_argument("unknown backlog");
}
