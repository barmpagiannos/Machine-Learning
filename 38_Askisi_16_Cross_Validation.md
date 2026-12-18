# Άσκηση 16: Αξιολόγηση Μοντέλου με Τεχνικές Cross-Validation (Διασταυρούμενη Επικύρωση)

**Εκφώνηση:**

Ένας οινολόγος θέλει να αξιολογήσει αξιόπιστα την ικανότητα γενίκευσης ενός **Δέντρου Απόφασης (`DecisionTreeClassifier`)** στην ταξινόμηση 3 ποικιλιών κρασιού, χρησιμοποιώντας ένα υποσύνολο **60 δειγμάτων** (20 δείγματα ανά ποικιλία) από το σύνολο δεδομένων **Wine** της `scikit-learn`. Επειδή ένα μεμονωμένο `train_test_split` εξαρτάται από το ποια δείγματα θα τύχουν στο test set, καλείστε να συγκρίνετε **5 διαφορετικές στρατηγικές Cross-Validation** (`KFold`, `StratifiedKFold`, `LeaveOneOut`, `LeavePOut`, `ShuffleSplit`) μέσω της συνάρτησης `cross_val_score`.

Χρησιμοποιώντας τις βιβλιοθήκες `sklearn.datasets`, `sklearn.tree` και `sklearn.model_selection`:

1. **Φόρτωση Δεδομένων & Αρχικοποίηση Ταξινομητή:**
   - Φορτώστε το σύνολο δεδομένων Wine και κρατήστε 20 δείγματα από κάθε μία από τις 3 κλάσεις (συνολικά 60 δείγματα), ορίζοντας επίσης τον βασικό ταξινομητή:
     ```python
     wine = datasets.load_wine()
     idx = list(range(0, 20)) + list(range(59, 79)) + list(range(130, 150))
     X = wine.data[idx]
     y = wine.target[idx]

     clf = DecisionTreeClassifier(random_state=42)
     ```
2. **K-Fold vs. Stratified K-Fold (`n_splits=5`):**
   - Εφαρμόστε `KFold(n_splits=5)` και `StratifiedKFold(n_splits=5)` μέσω `cross_val_score(clf, X, y, cv=...)`.
   - Για κάθε μέθοδο, εκτυπώστε τα επιμέρους scores (`scores`), τον μέσο όρο ακρίβειας (`scores.mean()`) και το πλήθος των επαναλήψεων (`len(scores)`).
3. **Εξαντλητικές Μέθοδοι (`LeaveOneOut` & `LeavePOut`):**
   - Εφαρμόστε `LeaveOneOut()` και `LeavePOut(p=2)` μέσω `cross_val_score`.
   - Εκτυπώστε τον μέσο όρο ακρίβειας (`scores.mean()`) και το συνολικό πλήθος αξιολογήσεων (`len(scores)`) για καθεμία.
4. **Shuffle Split & Συμπεράσματα:**
   - Εφαρμόστε `ShuffleSplit(train_size=0.6, test_size=0.3, n_splits=5, random_state=42)` και εκτυπώστε τα scores, τον μέσο όρο και το `len(scores)`.
   - **Ερώτηση Ερμηνείας:** Εκτυπώστε με ένα σύντομο `print` γιατί η μέθοδος `KFold(n_splits=5)` (χωρίς ανακάτεμα) πέτυχε πολύ χαμηλότερο μέσο score ($\approx 0.65$) σε σχέση με το `StratifiedKFold(n_splits=5)` ($\approx 0.87$) σε αυτά τα δεδομένα, καθώς και ποιο είναι το πρακτικό μειονέκτημα του `LeavePOut` σε μεγάλα σύνολα δεδομένων.
