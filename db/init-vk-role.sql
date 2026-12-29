\getenv app_password COMMENTS_POSTGRES_APP_PASSWORD
CREATE ROLE comments_app LOGIN PASSWORD :'app_password';
