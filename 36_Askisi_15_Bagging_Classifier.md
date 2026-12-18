# Άσκηση 15: Αντιμετώπιση του Overfitting με Bootstrap Aggregation (Bagging Classifier)

**Εκφώνηση:**

Ένα ιατρικό διαγνωστικό εργαστήριο θέλει να αυτοματοποιήσει την ταξινόμηση κυτταρικών δειγμάτων σε καλοήθη (`1`) ή κακοήθη (`0`) με βάση 30 μορφολογικά χαρακτηριστικά πυρήνων (όπως ακτίνα, υφή, περίμετρος, συμμετρία κ.ά.), αξιοποιώντας το ενσωματωμένο σύνολο δεδομένων **Breast Cancer Wisconsin** της `scikit-learn` (`datasets.load_breast_cancer(as_frame=True)`). Επειδή ένα μεμονωμένο **Δέντρο Απόφασης (`DecisionTreeClassifier`)** τείνει να υπερπροσαρμόζεται (overfit) στα δεδομένα εκπαίδευσης, καλείστε να εφαρμόσετε **Bagging (`BaggingClassifier`)** και να συγκρίνετε την απόδοσή του για διαφορετικό πλήθος εκτιμητών (`n_estimators`).

Χρησιμοποιώντας τις βιβλιοθήκες `matplotlib.pyplot`, `sklearn.datasets`, `sklearn.model_selection`, `sklearn.metrics`, `sklearn.tree` και `sklearn.ensemble`:

1. **Φόρτωση Δεδομένων & Διαχωρισμός (Train/Test Split):**
   - Φορτώστε το σύνολο δεδομένων μέσω `data = datasets.load_breast_cancer(as_frame=True)` και ορίστε τα `X = data.data` και `y = data.target`.
   - Χωρίστε τα δεδομένα σε σύνολο εκπαίδευσης (75%) και ελέγχου (25%) μέσω:
     ```python
     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7)
     ```
2. **Βασικός Ταξινομητής (Baseline — Μεμονωμένο Δέντρο Απόφασης):**
   - Δημιουργήστε ένα `DecisionTreeClassifier(random_state=7)` και εκπαιδεύστε το στο `(X_train, y_train)`.
   - Υπολογίστε και εκτυπώστε την ακρίβεια (`accuracy_score`) τόσο στο **Train set** όσο και στο **Test set** (με 4 δεκαδικά ψηφία), ώστε να εντοπίσετε το φαινόμενο του overfitting.
3. **Εκπαίδευση Bagging Classifier & Οπτικοποίηση Απόδοσης:**
   - Ορίστε τη λίστα με το πλήθος των βασικών ταξινομητών (δέντρων):
     ```python
     estimator_range = [2, 4, 6, 8, 10, 15, 20, 30]
     ```
   - Με έναν βρόχο `for`, εκπαιδεύστε για κάθε τιμή `n_estimators` ένα μοντέλο `BaggingClassifier(n_estimators=n_estimators, random_state=7)`, αποθηκεύστε κάθε μοντέλο στη λίστα `models` και την ακρίβειά του στο Test set στη λίστα `scores`.
   - Εκτυπώστε το μέγιστο score που επιτεύχθηκε καθώς και την αντίστοιχη τιμή `n_estimators`, και σχεδιάστε το διάγραμμα `estimator_range` ως προς `scores` (`marker='o'`) με κατάλληλο τίτλο και ετικέτες αξόνων.
4. **Ερμηνεία Αποτελεσμάτων:** Εξηγήστε σύντομα (σε 2–3 γραμμές) γιατί το μεμονωμένο δέντρο πετυχαίνει `1.0000` (100%) ακρίβεια στο Train set αλλά χαμηλότερη στο Test set, και πώς η δειγματοληψία με επανατοποθέτηση (*bootstrap sampling*) μαζί με την ψηφοφορία πλειοψηφίας (*majority vote*) του Bagging βελτιώνουν τη γενίκευση.
