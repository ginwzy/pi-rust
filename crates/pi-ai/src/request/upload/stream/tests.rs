use super::*;
use std::time::Duration;

#[test]
fn small_entities_share_the_counting_pass_and_large_entities_only_keep_the_length() {
    let cancel = CancellationToken::new();
    let mut measured = Measure::new(&cancel);
    let block = vec![b'x'; IN_MEMORY];
    measured.write_all(&block).unwrap();
    assert_eq!(measured.finish().unwrap(), block);

    let mut measured = Measure::new(&cancel);
    measured.write_all(&block).unwrap();
    measured.write_all(b"!").unwrap();
    assert_eq!(measured.prefix.capacity(), 0);
    assert_eq!(measured.finish(), Err(IN_MEMORY + 1));

    cancel.cancel();
    assert!(Measure::new(&cancel).write_all(b"!").is_err());
}

#[tokio::test]
async fn stopping_joins_the_encoder_while_its_only_channel_slot_is_full() {
    let (checkpoint, mut observed) = mpsc::unbounded_channel();
    let body = Body::new(BLOCK * 3, move |writer| {
        let block = vec![b'x'; BLOCK];
        writer.write_all(&block).map_err(|error| error.to_string())?;
        checkpoint.send("full").unwrap();
        let blocked = writer.write_all(&block);
        checkpoint.send("returned").unwrap();
        assert!(blocked.is_err());
        Ok(())
    });
    let cancel = CancellationToken::new();
    let (unread, producer) = body.start(&cancel);
    tokio::time::timeout(Duration::from_secs(5), async {
        assert_eq!(observed.recv().await, Some("full"));
        assert!(observed.try_recv().is_err());
        cancel.cancel();
        producer.finish().await.unwrap();
        assert_eq!(observed.recv().await, Some("returned"));
    })
    .await
    .unwrap();
    drop(unread);
}
