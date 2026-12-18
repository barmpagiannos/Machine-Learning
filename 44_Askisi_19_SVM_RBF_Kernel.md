# Άσκηση 19: Ταξινόμηση 3 Κλάσεων με Support Vector Machine (RBF Kernel)

**Εκφώνηση:**

Θέλετε να ταξινομήσετε **3 ποικιλίες κρασιού** (`target`: `0`, `1`, `2`) από το σύνολο δεδομένων **Wine** της `scikit-learn` (`datasets.load_wine()`), χρησιμοποιώντας **2 χημικά χαρακτηριστικά** —τον αλκοολικό τίτλο (`alcohol`, στήλη `0`) και τα φλαβονοειδή (`flavanoids`, στήλη `6`)— ώστε να μπορείτε να οπτικοποιήσετε τις περιοχές απόφασης σε 2 διαστάσεις με έναν μη-γραμμικό ταξινομητή **SVM (`kernel='rbf'`)**.

Χρησιμοποιώντας τις βιβλιοθήκες `matplotlib.pyplot`, `sklearn` (`datasets`, `svm`), `sklearn.model_selection`, `sklearn.preprocessing`, `sklearn.metrics` και `sklearn.inspection`:

1. **Φόρτωση Δεδομένων, Διαχωρισμός & Κανονικοποίηση:**
   - Φορτώστε το σύνολο δεδομένων Wine και κρατήστε τις στήλες `0` και `6`:
     ```python
     wine = datasets.load_wine()
     X = wine.data[:, [0, 6]]
     y = wine.target
     ```
   - Χωρίστε τα δεδομένα σε σύνολο εκπαίδευσης (75%) και ελέγχου (25%) μέσω `train_test_split(X, y, test_size=0.25, random_state=42)`.
   - Κανονικοποιήστε τα δεδομένα με `StandardScaler()` (εφαρμόζοντας `fit_transform` στο `X_train` και `transform` στο `X_test`).
2. **Εκπαίδευση & Αξιολόγηση SVM (RBF Kernel):**
   - Δημιουργήστε ένα μοντέλο `svm.SVC(kernel='rbf', C=1.0, gamma='scale')` και εκπαιδεύστε το στα κανονικοποιημένα δεδομένα εκπαίδευσης (`X_train_scaled, y_train`).
   - Υπολογίστε και εκτυπώστε την ακρίβεια (`accuracy_score`) στο `X_test_scaled` (με 4 δεκαδικά ψηφία) καθώς και το πλήθος των Support Vectors ανά κλάση (`clf.n_support_`).
3. **Οπτικοποίηση Περιοχών Απόφασης (3 Κλάσεις):**
   - Χρησιμοποιώντας τη συνάρτηση `DecisionBoundaryDisplay.from_estimator(clf, X_train_scaled, ...)`, σχεδιάστε τις περιοχές απόφασης για τις 3 ποικιλίες κρασιού και τοποθετήστε από πάνω τα σημεία εκπαίδευσης (`ax.scatter(...)`), προσθέτοντας τίτλο, ετικέτες αξόνων και υπόμνημα (`ax.legend(...)`).
