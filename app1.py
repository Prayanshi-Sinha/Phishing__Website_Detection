from flask import Flask, request, render_template, jsonify
import joblib
import pandas as pd
import numpy as np
import re
from urllib.parse import urlparse
import validators   # <-- added
import os

app = Flask(__name__)

model = joblib.load("phishing_model.pkl")
model_feature_names = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else None


def extract_features(url, base_df_columns=None):
    parsed = urlparse(url)
    hostname = parsed.netloc or parsed.path
    path = parsed.path or ""
    words_raw = re.split(r'\W+', url)
    word_lengths = [len(w) for w in words_raw if w]

    features = {
        'length_url': len(url),
        'length_hostname': len(hostname),
        'ip': 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname) else 0,
        'nb_dots': url.count('.'),
        'nb_hyphens': url.count('-'),
        'nb_at': url.count('@'),
        'nb_qm': url.count('?'),
        'nb_and': url.count('&'),
        'nb_or': url.count('|'),
        'nb_eq': url.count('='),
        'nb_underscore': url.count('_'),
        'nb_tilde': url.count('~'),
        'nb_percent': url.count('%'),
        'nb_slash': url.count('/'),
        'nb_star': url.count('*'),
        'nb_colon': url.count(':'),
        'nb_comma': url.count(','),
        'nb_semicolumn': url.count(';'),
        'nb_dollar': url.count('$'),
        'nb_space': url.count(' '),
        'nb_www': 1 if "www" in url else 0,
        'nb_com': 1 if ".com" in url else 0,
        'nb_dslash': url.count('//'),
        'http_in_path': 1 if "http" in path else 0,
        'https_token': 1 if "https" in url else 0,
        'ratio_digits_url': sum(c.isdigit() for c in url) / len(url),
        'ratio_digits_host': sum(c.isdigit() for c in hostname) / len(hostname) if hostname else 0,
        'punycode': 1 if "xn--" in hostname else 0,
        'port': 1 if ":" in hostname else 0,
        'tld_in_subdomain': 1 if len(hostname.split(".")) > 2 else 0,
        'abnormal_subdomain': 1 if len(hostname.split(".")) > 3 else 0,
        'nb_subdomains': len(hostname.split(".")) - 2 if len(hostname.split(".")) > 2 else 0,
        'prefix_suffix': 1 if "-" in hostname else 0,
        'random_domain': 0,
        'shortening_service': 1 if re.search(r"(bit\.ly|goo\.gl|tinyurl|ow\.ly)", url) else 0,
        'path_extension': 1 if "." in path else 0,
        'nb_redirection': url.count("//") - 1,
        'nb_external_redirection': 0,
        'length_words_raw': sum(word_lengths),
        'char_repeat': max([url.count(c) for c in set(url)]) / len(url),
        'shortest_word_host': min([len(w) for w in hostname.split(".")]) if hostname else 0,
        'shortest_word_path': min([len(w) for w in path.split("/") if w]) if path else 0,
        'longest_words_raw': max(word_lengths) if word_lengths else 0,
        'longest_word_host': max([len(w) for w in hostname.split(".")]) if hostname else 0,
        'longest_word_path': max([len(w) for w in path.split("/") if w]) if path else 0,
        'avg_words_raw': sum(word_lengths) / len(word_lengths) if word_lengths else 0,
        'avg_word_host': sum(len(w) for w in hostname.split(".")) / len(hostname.split(".")) if hostname else 0,
        'avg_word_path': sum(len(w) for w in path.split("/")) / len(path.split("/")) if path else 0,
        'phish_hints': 1 if "login" in url or "secure" in url or "account" in url else 0,
        'domain_in_brand': 0,
        'brand_in_subdomain': 0,
        'brand_in_path': 0,
        'suspicious_tld': 0,
        'statistical_report': 0,
        'nb_hyperlinks': url.count("http"),
        'ratio_intHyperlinks': 0,
        'ratio_extHyperlinks': 0,
        'ratio_nullHyperlinks': 0,
        'nb_extCSS': 0,
        'ratio_intRedirection': 0,
        'ratio_extRedirection': 0,
        'ratio_intErrors': 0,
        'ratio_extErrors': 0,
        'login_form': 0,
        'external_favicon': 0,
        'links_in_tags': 0,
        'submit_email': 1 if "mailto:" in url else 0,
        'ratio_intMedia': 0,
        'ratio_extMedia': 0,
        'sfh': 0,
        'iframe': 1 if "<iframe" in url else 0,
        'popup_window': 0,
        'safe_anchor': 0,
        'onmouseover': 0,
        'right_clic': 0,
        'empty_title': 0,
        'domain_in_title': 0,
        'domain_with_copyright': 0,
        'whois_registered_domain': 0,
        'domain_registration_length': 0,
        'domain_age': 0,
        'web_traffic': 0,
        'dns_record': 0,
        'google_index': 0,
        'page_rank': 0,
    }

    if base_df_columns:
        row = {c: features.get(c, 0) for c in base_df_columns}
        return pd.DataFrame([row], columns=base_df_columns)
    return pd.DataFrame([features])


def prepare_features(url):
    if model_feature_names:
        return extract_features(url, base_df_columns=model_feature_names)
    return extract_features(url)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_form():
    url = request.form.get("url", "").strip()

    # URL VALIDATION
    if not validators.url(url):
        return render_template("index.html", invalid_url=True)

    try:
        X = prepare_features(url)
        pred = model.predict(X)[0]

        proba = float(model.predict_proba(X)[:, 1][0]) if hasattr(model, "predict_proba") else "N/A"
        label = "Phishing" if int(pred) == 1 else "Legitimate"

        return render_template("index.html", result=label, prob=proba)

    except Exception as e:
        return render_template("index.html", result=f"Error: {e}", prob="")


if __name__ == "__main__":
    app.run(debug=True)
