use std::time::Duration;

use reqwest::header::{
    AUTHORIZATION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, COOKIE, HOST, HeaderMap, HeaderValue, LOCATION,
    PROXY_AUTHORIZATION, REFERER, TRANSFER_ENCODING, WWW_AUTHENTICATE,
};
use reqwest::{Client, Response, StatusCode, Url};
use tokio::time::Instant;

use super::{SendOptions, classify_response, request_error, retry_options, upload::stream::Body};
use crate::http::no_redirect_client_for_env;
use crate::retry::{ProviderRequestError, retry_provider_request};

const MAX_REDIRECTS: usize = 10;

pub(super) async fn send(
    url: String,
    mut headers: HeaderMap,
    body: Body,
    options: &SendOptions<'_>,
) -> Result<Response, ProviderRequestError> {
    let url =
        Url::parse(&url).map_err(|error| ProviderRequestError::transport(format!("Invalid request URL: {error}")))?;
    headers.entry(CONTENT_TYPE).or_insert(HeaderValue::from_static("application/json"));
    headers.insert(CONTENT_LENGTH, HeaderValue::from(body.length()));
    let client = no_redirect_client_for_env(options.env);
    retry_provider_request(|| attempt(&client, url.clone(), headers.clone(), &body, options), retry_options(options))
        .await
}

async fn attempt(
    client: &Client,
    mut url: Url,
    mut headers: HeaderMap,
    body: &Body,
    options: &SendOptions<'_>,
) -> Result<Response, ProviderRequestError> {
    let started = Instant::now();
    let mut post = true;
    for followed in 0..=MAX_REDIRECTS {
        if options.cancel.is_cancelled() {
            return Err(ProviderRequestError::aborted());
        }
        let (request, producer) = if post {
            let (upload, producer) = body.start(options.cancel);
            (client.post(url.clone()).body(upload), Some(producer))
        } else {
            (client.get(url.clone()), None)
        };
        let pending = async {
            let send = request.headers(headers.clone()).send();
            match options.timeout_ms {
                Some(timeout) => {
                    let remaining = Duration::from_millis(timeout).saturating_sub(started.elapsed());
                    tokio::time::timeout(remaining, send)
                        .await
                        .map_err(|_| ProviderRequestError::transport(format!("Request timed out after {timeout}ms")))?
                }
                None => send.await,
            }
            .map_err(request_error)
        };
        let response = tokio::select! {
            biased;
            _ = options.cancel.cancelled() => Err(ProviderRequestError::aborted()),
            result = pending => result,
        };
        if let Some(producer) = producer {
            producer
                .finish()
                .await
                .map_err(|error| ProviderRequestError::transport(format!("Upload producer failed: {error}")))?;
        }
        let response = response?;
        let Some(next) = destination(&response)? else {
            return tokio::select! {
                biased;
                _ = options.cancel.cancelled() => Err(ProviderRequestError::aborted()),
                result = classify_response(response, options.label) => result,
            };
        };
        if followed == MAX_REDIRECTS {
            return Err(ProviderRequestError::transport("Request failed: too many redirects"));
        }
        if matches!(response.status(), StatusCode::MOVED_PERMANENTLY | StatusCode::FOUND | StatusCode::SEE_OTHER) {
            post = false;
            for name in [CONTENT_TYPE, CONTENT_LENGTH, CONTENT_ENCODING, TRANSFER_ENCODING] {
                headers.remove(name);
            }
        }
        redirect_headers(&mut headers, &url, &next);
        url = next;
    }
    unreachable!("redirect count is bounded")
}

fn destination(response: &Response) -> Result<Option<Url>, ProviderRequestError> {
    if !matches!(
        response.status(),
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    ) {
        return Ok(None);
    }
    let next = response
        .headers()
        .get(LOCATION)
        .and_then(|location| location.to_str().ok())
        .and_then(|location| response.url().join(location).ok());
    if next.as_ref().is_some_and(|url| !matches!(url.scheme(), "http" | "https")) {
        return Err(ProviderRequestError::transport("Request failed: unsupported redirect URL scheme"));
    }
    Ok(next)
}

fn redirect_headers(headers: &mut HeaderMap, previous: &Url, next: &Url) {
    if previous.origin() != next.origin() {
        let sensitive: Vec<_> =
            headers.iter().filter(|(_, value)| value.is_sensitive()).map(|(name, _)| name.clone()).collect();
        for name in sensitive {
            headers.remove(name);
        }
        for name in [AUTHORIZATION, COOKIE, HOST, PROXY_AUTHORIZATION, WWW_AUTHENTICATE, REFERER] {
            headers.remove(name);
        }
        for name in ["cookie2", "cf-aig-authorization", "x-api-key", "api-key"] {
            headers.remove(name);
        }
    }
    if previous.scheme() != "https" || next.scheme() == "https" {
        let mut referer = previous.clone();
        let _ = referer.set_username("");
        let _ = referer.set_password(None);
        referer.set_fragment(None);
        if let Ok(value) = HeaderValue::from_str(referer.as_str()) {
            headers.insert(REFERER, value);
        }
    }
}
