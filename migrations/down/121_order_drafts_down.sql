-- One transaction. Disable first. Preserve every draft, source document and mail record.
DELETE FROM migration_markers WHERE name='121_order_drafts';
DO $$ BEGIN
    IF to_regclass('customer_order_drafts') IS NOT NULL AND to_regclass('order_confirmation_mail') IS NOT NULL THEN
        LOCK TABLE customer_order_drafts, order_confirmation_mail IN ACCESS EXCLUSIVE MODE;
        IF EXISTS(SELECT FROM customer_order_drafts) OR EXISTS(SELECT FROM order_confirmation_mail) THEN
            RAISE NOTICE '121 disabled. Retaining records and protected tables.';
        ELSE
            DROP TABLE order_confirmation_mail, customer_order_drafts;
        END IF;
    END IF;
END $$;
