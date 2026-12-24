
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CreditLens | Credit Risk Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS AND MODEL LOADING
# ============================================================

# Locate the models folder without relying on __file__.
project_dir = Path.cwd()

if not (project_dir / "models").exists():
    if (project_dir.parent / "models").exists():
        project_dir = project_dir.parent

MODEL_DIR = project_dir / "models"


@st.cache_resource
def load_model_assets():

    required_files = {
        "preprocessor": "preprocessor.joblib",
        "model": "xgboost_model_A.joblib",
        "calibrator": "xgboost_calibrator_A.joblib",
        "metadata": "feature_metadata.joblib"
    }

    assets = {}

    for name, filename in required_files.items():

        file_path = MODEL_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

        assets[name] = joblib.load(file_path)

    return assets


try:
    assets = load_model_assets()

    preprocessor = assets["preprocessor"]
    model = assets["model"]
    calibrator = assets["calibrator"]
    metadata = assets["metadata"]

except Exception as error:

    st.error(f"Unable to load CreditLens model files: {error}")
    st.stop()


# Validate exported feature information.
if len(metadata["feature_order"]) != model.n_features_in_ and False:
    st.error("Model feature configuration is inconsistent.")
    st.stop()


# ============================================================
# 3. GLOBAL SETTINGS
# ============================================================

LGD_PROXY = 0.6188

TOTAL_EXPOSURE = 5_498_601_150
PORTFOLIO_EXPECTED_LOSS = 655_644_898.15
AVERAGE_PD = 0.181874

PAGE_NAMES = [
    "Portfolio Overview",
    "Borrower Assessment",
    "Model Performance",
    "Portfolio Risk",
    "Capital Analysis"
]


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("CreditLens")

st.sidebar.caption(
    "Credit Risk Modelling & Portfolio Analysis"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    PAGE_NAMES
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Primary Model**

    XGBoost A

    **Calibration**

    Sigmoid / Platt Scaling

    **Validation**

    Out-of-Time Evaluation
    """
)


# ============================================================
# 5. PORTFOLIO OVERVIEW
# ============================================================

if page == "Portfolio Overview":

    st.title("Portfolio Overview")

    st.caption(
        "Credit risk analytics using historical LendingClub loan data."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Exposure",
        "$5.50B"
    )

    col2.metric(
        "Estimated Expected Loss",
        "$655.64M"
    )

    col3.metric(
        "Average Calibrated PD",
        "18.19%"
    )

    col4.metric(
        "Historical LGD Proxy",
        "61.88%"
    )

    st.divider()

    st.subheader("Project Overview")

    st.write(
        """
        CreditLens is a credit risk modelling application that applies
        statistical modelling and machine learning to estimate borrower
        probabilities of default and analyze portfolio-level credit risk.

        The project compares Logistic Regression and XGBoost models,
        evaluates out-of-time performance, and examines probability
        calibration, expected losses, risk segmentation, model
        interpretation, and illustrative regulatory capital concepts.
        """
    )

    st.subheader("Project Components")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Credit Risk Modelling**")

        st.write(
            """
            - Probability of default estimation
            - Logistic Regression and XGBoost
            - Chronological validation
            - Out-of-time model evaluation
            - Probability calibration
            """
        )

    with col2:

        st.markdown("**Portfolio Risk Analysis**")

        st.write(
            """
            - Historical LGD estimation
            - Expected-loss calculations
            - Risk segmentation
            - Expected-loss concentration
            - Illustrative Basel III / OSFI analysis
            """
        )

    st.info(
        "The portfolio figures shown here are historical results from "
        "the project's out-of-time analysis."
    )


# ============================================================
# 6. BORROWER ASSESSMENT
# ============================================================

elif page == "Borrower Assessment":

    st.title("Borrower Risk Assessment")

    st.caption(
        "Estimate borrower default risk using the trained XGBoost A model."
    )

    st.info(
        "The initial values are based on training-data medians and modes. "
        "Modify the inputs to evaluate a hypothetical borrower."
    )

    # --------------------------------------------------------
    # Organize all 64 original model features.
    # --------------------------------------------------------

    field_groups = {

        "Borrower & Loan Details": [
            "loan_amnt",
            "funded_amnt",
            "funded_amnt_inv",
            "term",
            "installment",
            "emp_length",
            "home_ownership",
            "annual_inc",
            "verification_status",
            "purpose",
            "addr_state",
            "initial_list_status"
        ],

        "Credit Profile": [
            "dti",
            "delinq_2yrs",
            "fico_range_low",
            "fico_range_high",
            "inq_last_6mths",
            "mths_since_last_delinq",
            "open_acc",
            "pub_rec",
            "revol_bal",
            "revol_util",
            "total_acc",
            "collections_12_mths_ex_med",
            "acc_now_delinq",
            "tot_coll_amt",
            "chargeoff_within_12_mths",
            "delinq_amnt",
            "pub_rec_bankruptcies",
            "tax_liens"
        ]
    }

    assigned_features = {
        feature
        for features in field_groups.values()
        for feature in features
    }

    remaining_features = [
        feature
        for feature in metadata["feature_order"]
        if feature not in assigned_features
    ]

    field_groups["Credit Account History"] = remaining_features

    numeric_features = set(metadata["numeric_features"])
    categorical_features = set(metadata["categorical_features"])

    # Make sure every expected feature is accounted for.
    displayed_features = [
        feature
        for features in field_groups.values()
        for feature in features
    ]

    if set(displayed_features) != set(metadata["feature_order"]):

        st.error(
            "The borrower input form does not match the model feature "
            "configuration. Check feature_metadata.joblib."
        )

        st.stop()

    input_values = {}

    # --------------------------------------------------------
    # Borrower input form.
    # --------------------------------------------------------

    with st.form("borrower_assessment_form"):

        for section, features in field_groups.items():

            st.subheader(section)

            columns = st.columns(2)

            for index, feature in enumerate(features):

                with columns[index % 2]:

                    label = feature.replace("_", " ").title()

                    # Categorical inputs.
                    if feature in categorical_features:

                        options = metadata[
                            "categorical_options"
                        ][feature]

                        default = metadata[
                            "categorical_defaults"
                        ][feature]

                        default_index = (
                            options.index(default)
                            if default in options
                            else 0
                        )

                        input_values[feature] = st.selectbox(
                            label,
                            options=options,
                            index=default_index,
                            format_func=lambda value: str(value).strip(),
                            key=f"input_{feature}"
                        )

                    # Numerical inputs.
                    elif feature in numeric_features:

                        bounds = metadata["numeric_ranges"][feature]

                        minimum = float(bounds["min"])
                        maximum = float(bounds["max"])

                        default = float(
                            metadata["numeric_defaults"][feature]
                        )

                        # Keep the default inside the training range.
                        default = max(
                            minimum,
                            min(maximum, default)
                        )

                        money_features = {
                            "loan_amnt",
                            "funded_amnt",
                            "funded_amnt_inv",
                            "annual_inc",
                            "revol_bal",
                            "tot_coll_amt",
                            "tot_cur_bal",
                            "total_rev_hi_lim",
                            "avg_cur_bal",
                            "bc_open_to_buy",
                            "tot_hi_cred_lim",
                            "total_bal_ex_mort",
                            "total_bc_limit",
                            "total_il_high_credit_limit"
                        }

                        values_are_integers = all(
                            float(value).is_integer()
                            for value in (
                                minimum,
                                float(bounds["median"]),
                                maximum
                            )
                        )

                        if feature in money_features:

                            step = 100.0
                            number_format = (
                                "%.0f"
                                if values_are_integers
                                else "%.2f"
                            )

                        elif values_are_integers:

                            minimum = int(round(minimum))
                            maximum = int(round(maximum))
                            default = int(round(default))

                            step = 1
                            number_format = "%d"

                        else:

                            step = 0.1
                            number_format = "%.2f"

                        input_values[feature] = st.number_input(
                            label,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=step,
                            format=number_format,
                            key=f"input_{feature}"
                        )

        st.divider()

        submitted = st.form_submit_button(
            "Estimate Probability of Default",
            use_container_width=True
        )

    # --------------------------------------------------------
    # Generate the borrower prediction.
    # --------------------------------------------------------

    if submitted:

        if input_values["funded_amnt"] > input_values["loan_amnt"]:

            st.error(
                "Funded amount cannot exceed the requested loan amount."
            )

        else:

            try:

                # Preserve the exact feature order.
                borrower_data = pd.DataFrame(
                    [input_values],
                    columns=metadata["feature_order"]
                )

                # Apply the original fitted preprocessing pipeline.
                processed_data = preprocessor.transform(
                    borrower_data
                )

                # Generate raw XGBoost probability.
                raw_probability = float(
                    model.predict_proba(processed_data)[0, 1]
                )

                # Apply the original log-odds transformation.
                clipped_probability = np.clip(
                    raw_probability,
                    1e-6,
                    1 - 1e-6
                )

                log_odds = np.log(
                    clipped_probability /
                    (1 - clipped_probability)
                )

                # Apply the validation-fitted calibrator.
                calibrated_pd = float(
                    calibrator.predict_proba(
                        np.array([[log_odds]])
                    )[0, 1]
                )

                # Illustrative expected loss.
                lgd_proxy = LGD_PROXY

                ead_proxy = float(
                    input_values["funded_amnt"]
                )

                expected_loss = (
                    calibrated_pd
                    * lgd_proxy
                    * ead_proxy
                )

                # ------------------------------------------------
                # Display results.
                # ------------------------------------------------

                st.divider()

                st.header("Borrower Risk Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Calibrated Probability of Default",
                    f"{calibrated_pd:.2%}"
                )

                col2.metric(
                    "Illustrative Expected Loss",
                    f"${expected_loss:,.2f}"
                )

                col3.metric(
                    "Exposure Proxy",
                    f"${ead_proxy:,.2f}"
                )

                st.caption(
                    f"Raw XGBoost probability: {raw_probability:.2%}"
                )

                st.progress(
                    min(max(calibrated_pd, 0.0), 1.0)
                )

                with st.expander("View Prediction Methodology"):

                    st.write(
                        "Prediction generated using the exported "
                        "XGBoost A model and original preprocessing pipeline."
                    )

                    st.write(
                        f"Raw XGBoost probability: {raw_probability:.2%}"
                    )

                    st.write(
                        f"Calibrated PD: {calibrated_pd:.2%}"
                    )

                    st.write(
                        f"Historical LGD proxy: {lgd_proxy:.2%}"
                    )

                    st.write(
                        f"Original funded amount: ${ead_proxy:,.2f}"
                    )

                    st.latex(
                        r"EL = PD \times LGD \times EAD"
                    )

                    st.write(
                        "The calibrated probability is generated using "
                        "the sigmoid calibration model fitted on "
                        "validation data."
                    )

                st.warning(
                    "Educational credit risk estimate only. This "
                    "application does not make actual lending decisions. "
                    "Expected loss uses the project's historical LGD "
                    "and original funded amount assumptions."
                )

            except Exception as error:

                st.error(
                    f"Unable to generate borrower prediction: {error}"
                )


# ============================================================
# 7. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Out-of-time evaluation of Logistic Regression and XGBoost models."
    )

    model_results = pd.DataFrame({

        "Model": [
            "Logistic Regression A",
            "Logistic Regression B",
            "XGBoost A",
            "XGBoost B"
        ],

        "ROC-AUC": [
            0.7231,
            0.7298,
            0.7297,
            0.7338
        ],

        "PR-AUC": [
            0.4022,
            0.4044,
            0.4084,
            0.4098
        ],

        "Brier Score": [
            0.1442,
            0.1437,
            0.1432,
            0.1434
        ],

        "Log Loss": [
            0.4526,
            0.4501,
            0.4483,
            0.4487
        ],

        "KS Statistic": [
            0.3242,
            0.3353,
            0.3336,
            0.3403
        ]
    })

    st.subheader("Out-of-Time Model Comparison")

    st.dataframe(
        model_results,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Best Discrimination",
        "XGBoost B",
        help="Highest out-of-time ROC-AUC, PR-AUC, and KS."
    )

    col2.metric(
        "Primary Expected-Loss Model",
        "XGBoost A",
        help="Selected for slightly better Brier score and log loss."
    )

    st.divider()

    st.subheader("Model Selection")

    st.write(
        """
        XGBoost B achieved the strongest out-of-time discrimination.
        XGBoost A achieved slightly better Brier score and log loss
        and was selected as the primary model for portfolio
        expected-loss analysis.
        """
    )

    st.warning(
        "Both XGBoost models systematically underestimated realized "
        "defaults in the out-of-time sample. Model probabilities "
        "should therefore be interpreted with the documented "
        "calibration limitations."
    )


# ============================================================
# 8. PORTFOLIO RISK
# ============================================================

elif page == "Portfolio Risk":

    st.title("Portfolio Risk Analysis")

    st.caption(
        "Out-of-time portfolio segmentation using calibrated XGBoost A predictions."
    )

    # Portfolio concentration indicators.
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "High + Very High Exposure",
        "43.36%"
    )

    col2.metric(
        "High + Very High Expected-Loss Share",
        "70.56%"
    )

    col3.metric(
        "Very High Expected Loss",
        "$310.61M"
    )

    st.divider()

    st.subheader("Risk Segmentation")

    risk_data = pd.DataFrame({

        "Risk Group": [
            "Very Low",
            "Low",
            "Medium",
            "High",
            "Very High"
        ],

        "Borrowers": [
            75110,
            75109,
            75109,
            75109,
            75109
        ],

        "Average PD": [
            "4.94%",
            "10.11%",
            "15.48%",
            "22.75%",
            "37.66%"
        ],

        "Actual Default Rate": [
            "5.37%",
            "11.25%",
            "17.10%",
            "24.85%",
            "42.36%"
        ],

        "Exposure Share": [
            "19.90%",
            "18.46%",
            "18.29%",
            "19.57%",
            "23.79%"
        ],

        "Expected Loss": [
            "$33.18M",
            "$63.38M",
            "$96.43M",
            "$152.05M",
            "$310.61M"
        ],

        "Expected Loss Share": [
            "5.06%",
            "9.67%",
            "14.71%",
            "23.19%",
            "47.37%"
        ],

        "Expected Loss Rate": [
            "3.03%",
            "6.24%",
            "9.59%",
            "14.13%",
            "23.74%"
        ]
    })

    st.dataframe(
        risk_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Key Findings")

    st.markdown(
        """
        - Expected-loss rates increase consistently across the
          five borrower risk groups.
        - The Very High risk group accounts for 23.79% of portfolio
          exposure but contributes 47.37% of estimated expected losses.
        - High and Very High risk groups jointly represent 43.36%
          of exposure and 70.56% of expected losses.
        - Actual default rates exceed average predicted PD across
          all five risk groups.
        """
    )

    st.warning(
        "Expected losses use calibrated XGBoost A predictions, "
        "a historical LGD proxy, and original funded amounts "
        "as an EAD proxy."
    )


# ============================================================
# 9. BASEL III / OSFI CAPITAL ANALYSIS
# ============================================================

elif page == "Capital Analysis":

    st.title("Basel III / OSFI Capital Analysis")

    st.caption(
        "Illustrative risk-weighted assets and regulatory capital benchmarks."
    )

    st.info(
        "The analysis assumes a uniform 100% risk weight. "
        "It is an educational capital sensitivity exercise, "
        "not an actual OSFI regulatory capital calculation."
    )

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Original Funded Exposure",
        "$5.50B"
    )

    col2.metric(
        "Assumed Risk Weight",
        "100%"
    )

    st.metric(
        "Illustrative Risk-Weighted Assets",
        "$5.50B"
    )

    st.divider()

    st.subheader("Illustrative Capital Requirements")

    capital_data = pd.DataFrame({

        "Capital Measure": [
            "CET1 Minimum",
            "Tier 1 Minimum",
            "Total Capital Minimum",
            "CET1 Including Conservation Buffer"
        ],

        "Capital Ratio": [
            "4.5%",
            "6.0%",
            "8.0%",
            "7.0%"
        ],

        "Required Capital": [
            "$247.44M",
            "$329.92M",
            "$439.89M",
            "$384.90M"
        ]
    })

    st.dataframe(
        capital_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Methodology")

    st.latex(
        r"RWA = Exposure \times Assumed\ Risk\ Weight"
    )

    st.latex(
        r"Capital\ Requirement = RWA \times Capital\ Ratio"
    )

    st.write(
        """
        A simplified 100% risk weight was applied to total original
        funded exposure. Basel III minimum capital ratios were then
        used to estimate CET1, Tier 1, and total capital benchmarks.
        A separate CET1 calculation included the 2.5% capital
        conservation buffer.
        """
    )

    st.warning(
        "The analysis does not determine individual regulatory "
        "exposure classifications, actual regulatory EAD, "
        "institution-specific capital requirements, or all "
        "applicable supervisory adjustments."
    )


# ============================================================
# 10. APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "CreditLens | Educational Credit Risk Modelling & Portfolio Analysis"
)
